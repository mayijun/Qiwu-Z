#!/usr/bin/env python3
"""AutoDL 主机租约登记表：记录「哪个实验正在哪台远程主机上跑」，实验结束即释放。

为什么需要：`.env.autodl` 支持多台主机且**不设默认值**，Agent 每次用远程必须先显式选机；
多机并行时还需要一个共享事实源回答「这台机器现在是否空闲」，避免两个 Agent 同时抢同一张卡。
租约与主机状态写入仓库本地 `.trae/autodl/registry.json`（`.trae/` 已被 .gitignore 忽略，
不进版本库、不写进报告）。

用法：
    python dev/autodl_lease.py list
    python dev/autodl_lease.py acquire --host westb4090 --experiment c301-align-smoke \
        --run jepa_0.3b_c301 --log /root/tf-logs/jepa --ttl-hours 12
    python dev/autodl_lease.py release --id L0003
    python dev/autodl_lease.py release --experiment c301-align-smoke
    python dev/autodl_lease.py status --id L0003
    python dev/autodl_lease.py list --all --json

    # —— 预约释放（关机 / 释放实例前的强制状态）——
    python dev/autodl_lease.py reserve-release --host nma1a800 \
        --reason "A800 实例准备释放" --deadline 2026-12-15T22:00+08:00 \
        --migrate-to experiments/2026-12-14_safe-exit-nma1a800/raw
    python dev/autodl_lease.py drain-check  --host nma1a800      # 是否还有活跃任务
    python dev/autodl_lease.py drain-archive --host nma1a800 --dest experiments/2026-12-14_safe-exit-nma1a800/raw
    python dev/autodl_lease.py cancel-release --host nma1a800    # 关机释放完成后由预约人撤销

约定：
- 一台主机同一时间只允许一条 active 租约（单卡即单实验）。`acquire` 遇到占用直接失败并报出
  占用方；确认对方已死可用 `release --id` 清掉，不要凭猜测换机。
- 租约带 TTL（默认 12h，`--ttl-hours` 可调）。过期租约记为 stale，不再占机，但保留在历史里，
  由人确认后 release。
- 实验结束（含失败、中止）必须 release，只登记 `released_at`，不删除历史。
- **预约释放**：主机一旦被 `reserve-release` 标记，`acquire` 一律拒绝（不论是否空闲），
  并在 `list` 顶部给出警示。其他 Agent 必须先迁移产物、让在跑实验自然结束，不得
  `cancel-release` 别人的预约（`--force` 仅限预约人或用户明确要求时使用）。
- 主机档案从 `.env.autodl` 的 `AUTODL_<PROFILE>_{HOST,PORT,USER,KEY}` 行解析，
  本脚本不硬编码任何主机，也不读取密码。
"""

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENV = REPO / ".env.autodl"
DEFAULT_REGISTRY = REPO / ".trae" / "autodl" / "registry.json"
DEFAULT_TTL_HOURS = 12.0
HOST_RE = re.compile(r"^\s*export\s+AUTODL_([A-Za-z0-9]+)_HOST=(.+?)\s*$")
PROFILE_RE = re.compile(r"^\s*export\s+AUTODL_([A-Za-z0-9]+)_(HOST|PORT|USER|KEY)=(.*?)\s*$")
ACTIVE, EXPIRED, RELEASED = "active", "expired", "released"
RESERVED = "reserved_release"
# drain-check 在远端执行的探测：GPU/显存、GPU 计算进程数、非系统 python 任务数与其命令行。
REMOTE_PROBE = (
    "date -Iseconds; hostname; "
    "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo NO_GPU; "
    "printf 'compute_apps='; nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . ; "
    "printf 'py_procs='; ps aux | grep '[p]ython' | grep -vE 'jupyter|tensorboard' | wc -l; "
    "ps aux | grep '[p]ython' | grep -vE 'jupyter|tensorboard' | sed -E 's/(.{120}).*/\\1.../' | head -5; "
    "printf 'disk='; df -h /root/autodl-tmp 2>/dev/null | tail -1"
)


def _now():
    return dt.datetime.now().astimezone()


def _iso(t):
    return t.isoformat(timespec="seconds")


def _parse_ts(s):
    return dt.datetime.fromisoformat(s) if s else None


def parse_profiles(env_path):
    """解析 AUTODL_<PROFILE> 的 host/port/user/key；只读连接字段，不读取密码。"""
    profiles = {}
    if not Path(env_path).exists():
        return profiles
    for line in Path(env_path).read_text(encoding="utf-8").splitlines():
        m = PROFILE_RE.match(line)
        if not m:
            continue
        name, field, value = m.group(1).lower(), m.group(2).lower(), m.group(3).strip().strip("'\"")
        profiles.setdefault(name, {})[field] = value
    return profiles


def parse_hosts(env_path):
    """从 .env.autodl 解析实例档案名 -> 主机地址；只读 HOST 行，不读取密码。"""
    hosts = {}
    if not Path(env_path).exists():
        return hosts
    for line in Path(env_path).read_text(encoding="utf-8").splitlines():
        m = HOST_RE.match(line)
        if m:
            hosts[m.group(1).lower()] = m.group(2).strip().strip("'\"")
    return hosts


def lease_state(lease, t):
    if lease.get("released_at"):
        return RELEASED
    exp = _parse_ts(lease.get("expires_at"))
    if exp is not None and t > exp:
        return EXPIRED
    return ACTIVE


def _reservation(reg, host):
    return (reg.data.get("reservations") or {}).get(host)


def _session_id():
    return os.environ.get("TRAE_CHAT_SESSION_ID", "")


def _reservation_banner(host, res):
    """预约警示：所有读 list / drain-check 的 Agent 都会看到这段文本。"""
    me = _session_id()
    owner = res.get("by") or "unknown"
    same = "（就是你）" if me and owner == me else ""
    return (
        f"⚠ 主机 {host} 已预约释放，禁止启动新实验{'' if same else '（预约人 ' + owner + same + '）'}\n"
        f"   reason={res.get('reason') or '-'}  at={res.get('created_at') or '-'}  "
        f"deadline={res.get('deadline') or '-'}\n"
        f"   migrate_to={res.get('migrate_to') or '-'}  note={res.get('note') or '-'}\n"
        f"   → 先 `drain-check --host {host}` 确认无活跃任务，"
        f"`drain-archive --host {host} --dest <本地目录>` 迁移 tf-logs / run 目录 / 源码快照；\n"
        f"   → 关机释放后由预约人 `cancel-release --host {host}`；不要 release 别人的预约。"
    )


class Registry:
    """带文件锁的注册表；读改写都在同一把锁内完成，避免并发 Agent 互相覆盖。"""

    def __init__(self, path):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(".lock")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.lock_path, "a+", encoding="utf-8")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        self.data = self._read()
        return self

    def __exit__(self, *exc):
        fcntl.flock(self._fh, fcntl.LOCK_UN)
        self._fh.close()
        return False

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _read(self):
        if not self.path.exists():
            return {"version": 2, "next_id": 1, "leases": [], "reservations": {}}
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        blob.setdefault("version", 2)
        blob.setdefault("next_id", 1)
        blob.setdefault("leases", [])
        blob.setdefault("reservations", {})
        return blob


def cmd_list(reg, args):
    hosts = parse_hosts(args.env)
    t = _now()
    reservations = reg.data.get("reservations") or {}
    rows = list(reg.data["leases"])
    if not args.all:
        rows = [x for x in rows if lease_state(x, t) != RELEASED]
    if args.json:
        print(json.dumps({
            "next_id": reg.data["next_id"],
            "hosts": hosts,
            "reservations": reservations,
            "leases": [dict(x, state=lease_state(x, t)) for x in rows],
        }, ensure_ascii=False, indent=2))
        return

    print(f"主机档案（{args.env}）：{', '.join(hosts) if hosts else '（未找到，请检查 .env.autodl）'}")
    print(f"租约表：{reg.path}\n")
    for host, res in sorted(reservations.items()):
        print(_reservation_banner(host, res))
        print()
    print(f"{'host':<12} {'state':<10} {'lease':<7} {'experiment':<24} {'run':<22} "
          f"{'started':<20} {'ttl':>5}  log")
    known = list(hosts)
    for name in sorted({x["host"] for x in rows} - set(known)):
        known.append(name)
    for name in known:
        live = [x for x in rows if x["host"] == name]
        if not live:
            state = RESERVED if name in reservations else "free"
            print(f"{name:<12} {state:<10} {'-':<7} {'-':<24} {'-':<22} {'-':<20} {'-':>5}  -")
            continue
        for lease in live:
            print(f"{name:<12} {lease_state(lease, t):<10} {lease['id']:<7} "
                  f"{lease.get('experiment') or '-':<24} {lease.get('run') or '-':<22} "
                  f"{lease.get('started_at') or '-':<20} {lease.get('ttl_hours', '-'):>5}  "
                  f"{lease.get('log') or '-'}")
    if not args.all:
        print("\n（stale = 超过 TTL 未释放；确认后可 release。"
              "reserved_release = 该机预约释放，禁止新实验。--all 查看已释放历史）")


def cmd_acquire(reg, args):
    hosts = parse_hosts(args.env)
    t = _now()
    host = args.host.lower()
    if not hosts:
        sys.exit(f"未在 {args.env} 找到任何实例档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    if host not in hosts:
        sys.exit(f"未知主机档案 '{args.host}'；可选：{', '.join(hosts)}")
    others = ", ".join(h for h in hosts if h != host and not _reservation(reg, h)) or "（无其他可用档案）"
    res = _reservation(reg, host)
    if res:
        sys.exit(
            f"主机 {host} 已预约释放，禁止启动新实验。\n"
            f"  预约人={res.get('by') or 'unknown'} at={res.get('created_at') or '-'} "
            f"reason={res.get('reason') or '-'} deadline={res.get('deadline') or '-'}\n"
            f"  正确做法：换一台主机（{others}）；或先用 "
            f"`python dev/autodl_lease.py drain-check --host {host}` 核验、"
            f"`drain-archive --host {host} --dest <本地目录>` 迁移产物，之后由预约人关机释放。\n"
            f"  不得 release / cancel-release 别人的预约；确需取消由预约人执行，"
            f"或用 `--force` 并在 note 中说明原因。"
        )
    busy = [x for x in reg.data["leases"] if x["host"] == host and lease_state(x, t) == ACTIVE]
    if busy:
        b = busy[0]
        sys.exit(
            f"主机 {host} 已被 {b['id']} 占用：experiment={b.get('experiment')} "
            f"run={b.get('run') or '-'} started={b.get('started_at')} "
            f"ttl={b.get('ttl_hours')}h log={b.get('log') or '-'}\n"
            f"确认该实验已结束可 `python dev/autodl_lease.py release --id {b['id']}` 后再 acquire；"
            f"否则换一台：{others}"
        )
    lease_id = f"L{int(reg.data['next_id']):04d}"
    reg.data["next_id"] = int(reg.data["next_id"]) + 1
    lease = {
        "id": lease_id,
        "host": host,
        "experiment": args.experiment,
        "run": args.run or "",
        "log": args.log or "",
        "note": args.note or "",
        "started_at": _iso(t),
        "ttl_hours": args.ttl_hours,
        "expires_at": _iso(t + dt.timedelta(hours=args.ttl_hours)),
        "released_at": None,
    }
    reg.data["leases"].append(lease)
    reg.save()
    print(f"已占用 {host}：{lease_id} experiment={lease['experiment']} "
          f"run={lease['run'] or '-'} ttl={args.ttl_hours}h 到期={lease['expires_at']}")
    print(f"提醒：实验结束（含失败/中止）执行 "
          f"`python dev/autodl_lease.py release --id {lease_id}` 释放主机。")


def _select(reg, args, t):
    """按 --id 或 --experiment 选中一条租约；--id 允许查看已释放记录。"""
    if args.id:
        hit = [x for x in reg.data["leases"] if x["id"].upper() == args.id.upper()]
        if not hit:
            sys.exit(f"没有租约 {args.id}")
        return hit
    if not args.experiment:
        sys.exit("请用 --id 或 --experiment 指定租约")
    hit = [x for x in reg.data["leases"]
           if x.get("experiment") == args.experiment and lease_state(x, t) != RELEASED]
    if not hit:
        sys.exit(f"没有未释放的租约 experiment={args.experiment}")
    if len(hit) > 1:
        sys.exit(f"experiment={args.experiment} 对应多条未释放租约"
                 f"（{', '.join(x['id'] for x in hit)}），请用 --id 指定")
    return hit


def cmd_release(reg, args):
    t = _now()
    lease = _select(reg, args, t)[0]
    if lease.get("released_at"):
        print(f"{lease['id']} 已于 {lease['released_at']} 释放，无需重复操作")
        return
    lease["released_at"] = _iso(t)
    reg.save()
    print(f"已释放 {lease['host']}：{lease['id']} experiment={lease.get('experiment')} "
          f"run={lease.get('run') or '-'} 释放时间={lease['released_at']}")
    res = _reservation(reg, lease["host"])
    if res:
        print(f"注意：{lease['host']} 仍处于预约释放状态（{res.get('reason') or '-'}），"
              f"新实验依旧会被拒绝；关机释放完成后执行 "
              f"`python dev/autodl_lease.py cancel-release --host {lease['host']}`。")


def cmd_status(reg, args):
    t = _now()
    for lease in _select(reg, args, t):
        print(json.dumps(dict(lease, state=lease_state(lease, t)), ensure_ascii=False, indent=2))


# ---------------------------------------------------------------- 预约释放
def cmd_reserve_release(reg, args):
    hosts = parse_hosts(args.env)
    host = args.host.lower()
    if not hosts:
        sys.exit(f"未在 {args.env} 找到任何实例档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    if host not in hosts:
        sys.exit(f"未知主机档案 '{args.host}'；可选：{', '.join(hosts)}")
    me = args.by or _session_id() or "unknown"
    res = reg.data.setdefault("reservations", {})
    old = res.get(host)
    if old and not args.force and old.get("by") not in (None, "", me):
        sys.exit(f"主机 {host} 已有预约（by={old.get('by')} reason={old.get('reason')}），"
                 f"不得覆盖他人预约；如确认过时请用 --force")
    res[host] = {
        "state": RESERVED,
        "reason": args.reason,
        "by": me,
        "created_at": _iso(_now()),
        "deadline": args.deadline or "",
        "migrate_to": args.migrate_to or "",
        "note": args.note or "",
    }
    reg.save()
    print(f"已登记预约释放：{host} reason={args.reason} by={me} "
          f"deadline={args.deadline or '-'}")
    print("此后该主机的 acquire 会被拒绝；在跑实验请让其自然结束，然后执行：")
    print(f"  1) python dev/autodl_lease.py drain-check --host {host}")
    print(f"  2) python dev/autodl_lease.py drain-archive --host {host} --dest <本地归档目录>")
    print(f"  3) 关机 / 释放实例后：python dev/autodl_lease.py cancel-release --host {host}")


def cmd_cancel_release(reg, args):
    host = args.host.lower()
    res = reg.data.get("reservations") or {}
    if host not in res:
        sys.exit(f"主机 {host} 没有预约释放记录")
    me = args.by or _session_id()
    owner = res[host].get("by")
    if owner and me and owner != me and not args.force:
        sys.exit(f"预约由 {owner} 建立，当前会话 {me} 不得取消；确需取消用 --force 并说明原因")
    res.pop(host)
    reg.save()
    print(f"已取消 {host} 的预约释放（by={owner or '-'}）")


def _ssh_prefix(profile):
    host = profile.get("host", "")
    user = profile.get("user") or "root"
    port = profile.get("port") or "22"
    key = profile.get("key") or ""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", str(port)]
    key_path = Path(key).expanduser() if key else None
    if key_path and key_path.exists():
        cmd += ["-i", str(key_path)]
    cmd.append(f"{user}@{host}")
    return cmd


def _profile_or_exit(env_path, host_arg):
    profiles = parse_profiles(env_path)
    host = host_arg.lower()
    if not profiles:
        sys.exit(f"未在 {env_path} 找到任何实例档案，请先配置 .env.autodl")
    if host not in profiles:
        sys.exit(f"未知主机档案 '{host_arg}'；可选：{', '.join(profiles)}")
    return host, profiles[host]


def cmd_drain_check(reg, args):
    host, prof = _profile_or_exit(args.env, args.host)
    t = _now()
    res = _reservation(reg, host)
    active = [x for x in reg.data["leases"] if x["host"] == host and lease_state(x, t) == ACTIVE]
    print(f"== {host} 租约状态")
    if res:
        print(_reservation_banner(host, res))
    else:
        print("   未预约释放（如需关机请先 reserve-release）")
    for lease in active:
        print(f"   active {lease['id']} experiment={lease.get('experiment')} "
              f"run={lease.get('run') or '-'} started={lease.get('started_at')}")
    if not active:
        print("   无 active 租约")

    print(f"\n== {host} 远端探测")
    try:
        proc = subprocess.run(_ssh_prefix(prof) + [REMOTE_PROBE],
                              capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print("   探测超时")
        sys.exit(3)
    out = (proc.stdout or "").strip()
    if proc.returncode != 0:
        print(out or (proc.stderr or "").strip())
        print("\n结论：UNREACHABLE —— 可能已关机或网络不可达；若已关机，直接 cancel-release 收尾。")
        sys.exit(3)
    for line in out.splitlines():
        print("   " + line)
    apps = py = 0
    for line in out.splitlines():
        if line.startswith("compute_apps="):
            apps = int(re.sub(r"\D", "", line) or 0)
        elif line.startswith("py_procs="):
            py = int(re.sub(r"\D", "", line) or 0)
    print()
    if apps or py:
        print(f"结论：BUSY —— GPU 计算进程 {apps} 个、非系统 python 任务 {py} 个，"
              f"现在关机/释放会打断在跑实验。等其自然结束再复查。")
        sys.exit(4)
    print("结论：IDLE —— 无可观测的 GPU/python 任务。")
    if active:
        print("提示：仍有 active 租约；确认对应 run 已完成后 release。")
    if res:
        print("下一步：drain-archive 归档产物 → 关机/释放 → cancel-release。")


def _rsync(ssh_prefix, remote, local, extra=(), dry_run=False):
    e = " ".join(ssh_prefix[:-1])
    cmd = ["rsync", "-a", "--partial", "-e", e, *extra, remote, local]
    print("$ " + " ".join(cmd) + ("   [dry-run]" if dry_run else ""))
    if dry_run:
        return 0
    return subprocess.run(cmd).returncode


def cmd_drain_archive(reg, args):
    host, prof = _profile_or_exit(args.env, args.host)
    t = _now()
    active = [x for x in reg.data["leases"] if x["host"] == host and lease_state(x, t) == ACTIVE]
    if active and not args.allow_active:
        sys.exit(f"主机 {host} 仍有 active 租约（{active[0]['id']} {active[0].get('experiment')}）；"
                 f"为避免拷到半成品，先等实验结束或显式 --allow-active")
    user = prof.get("user") or "root"
    remote = f"{user}@{prof.get('host')}"
    ssh_prefix = _ssh_prefix(prof)
    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"归档 {host} -> {dest}")

    jobs = []
    if args.logs:
        jobs.append(("/root/tf-logs/", dest / "logs", ()))
    if args.repo:
        jobs.append(("/root/JEPA/", dest / "repo",
                     ("--exclude", ".venv/", "--exclude", "__pycache__/",
                      "--exclude", "*.pyc", "--exclude", ".git/")))
    run_dirs = []
    if args.runs:
        ls_cmd = ssh_prefix + [f"ls -d /root/autodl-tmp/{args.run_glob} 2>/dev/null"]
        proc = subprocess.run(ls_cmd, capture_output=True, text=True, timeout=args.timeout)
        run_dirs = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        print(f"run 目录（glob={args.run_glob}）：{len(run_dirs)} 个")
        for d in run_dirs:
            jobs.append((d.rstrip("/") + "/", dest / "runs" / Path(d).name, ()))

    for remote_path, local_path, extra in jobs:
        local_path.mkdir(parents=True, exist_ok=True)
        rc = _rsync(ssh_prefix, f"{remote}:{remote_path}", str(local_path) + "/",
                    extra=extra, dry_run=args.dry_run)
        if rc:
            print(f"[warn] rsync 返回 {rc}：{remote_path}")

    if not args.dry_run:
        manifest = dest / "manifest.txt"
        inv_cmd = ssh_prefix + [
            "echo \"captured_at: $(date -Iseconds)\"; echo \"host: $(hostname)\"; "
            "df -h / /root/autodl-tmp 2>/dev/null | tail -2; "
            "echo '=== FILES (epoch size path)'; "
            "find /root/autodl-tmp /root/tf-logs -type f -printf '%T@ %s %p\\n' 2>/dev/null | sort -n"
        ]
        proc = subprocess.run(inv_cmd, capture_output=True, text=True, timeout=args.timeout)
        manifest.write_text(proc.stdout or "", encoding="utf-8")
        print(f"清单：{manifest}（{len((proc.stdout or '').splitlines())} 行）")
        sha_cmd = ssh_prefix + [
            "find /root/autodl-tmp -name '*.pt' -size +100M -print0 2>/dev/null | "
            "xargs -0 -r sha256sum"
        ]
        proc = subprocess.run(sha_cmd, capture_output=True, text=True, timeout=args.timeout)
        (dest / "sha256_remote.txt").write_text(proc.stdout or "", encoding="utf-8")
        du = subprocess.run(["du", "-sh", str(dest)], capture_output=True, text=True)
        print(f"完成：{du.stdout.strip() or dest}")
    print("下一步：关机 / 释放实例后执行 "
          f"`python dev/autodl_lease.py cancel-release --host {host}`。")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=str(DEFAULT_REGISTRY),
                   help="租约表路径（默认 .trae/autodl/registry.json）")
    p.add_argument("--env", default=str(DEFAULT_ENV), help="实例档案文件（默认 .env.autodl）")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="列主机占用情况")
    pl.add_argument("--all", action="store_true", help="包含已释放历史")
    pl.add_argument("--json", action="store_true", help="机器可读输出")
    pl.set_defaults(func=cmd_list)

    pa = sub.add_parser("acquire", help="占用一台主机并登记实验")
    pa.add_argument("--host", required=True, help="主机档案名（见 jepa_autodl_profiles / .env.autodl）")
    pa.add_argument("--experiment", required=True, help="实验 slug（与 experiments/ 目录或报告编号一致）")
    pa.add_argument("--run", default="", help="具体 run 名（远程日志 / checkpoint 名）")
    pa.add_argument("--log", default="", help="远程日志目录，便于定位证据")
    pa.add_argument("--note", default="", help="补充说明（如唯一变量、manifest）")
    pa.add_argument("--ttl-hours", type=float, default=DEFAULT_TTL_HOURS,
                    help=f"租约有效期（小时，默认 {DEFAULT_TTL_HOURS:g}；超时视为 stale 不再占机）")
    pa.set_defaults(func=cmd_acquire)

    pr = sub.add_parser("release", help="实验结束释放主机")
    pr.add_argument("--id", default="", help="租约 id，如 L0003")
    pr.add_argument("--experiment", default="", help="按实验 slug 释放（须唯一匹配未释放租约）")
    pr.set_defaults(func=cmd_release)

    ps = sub.add_parser("status", help="查看单条租约详情")
    ps.add_argument("--id", default="", help="租约 id")
    ps.add_argument("--experiment", default="", help="按实验 slug 查询")
    ps.set_defaults(func=cmd_status)

    pres = sub.add_parser("reserve-release", help="标记某主机预约释放（禁止新实验）")
    pres.add_argument("--host", required=True, help="主机档案名")
    pres.add_argument("--reason", required=True, help="预约原因（如 A800 实例准备释放）")
    pres.add_argument("--deadline", default="", help="预约截止时间（ISO8601，可选）")
    pres.add_argument("--migrate-to", default="", help="约定迁移目标目录（本地路径，便于其他 Agent 对齐）")
    pres.add_argument("--note", default="", help="补充说明")
    pres.add_argument("--by", default="", help="预约人标识（默认取 TRAE_CHAT_SESSION_ID）")
    pres.add_argument("--force", action="store_true", help="覆盖他人预约（仅用户明确要求时使用）")
    pres.set_defaults(func=cmd_reserve_release)

    pc = sub.add_parser("cancel-release", help="取消预约释放（关机释放完成后调用）")
    pc.add_argument("--host", required=True, help="主机档案名")
    pc.add_argument("--by", default="", help="操作人标识（默认取 TRAE_CHAT_SESSION_ID）")
    pc.add_argument("--force", action="store_true", help="取消他人预约（仅用户明确要求时使用）")
    pc.set_defaults(func=cmd_cancel_release)

    pd = sub.add_parser("drain-check", help="核验预约主机是否已无活跃任务（可安全关机）")
    pd.add_argument("--host", required=True, help="主机档案名")
    pd.add_argument("--timeout", type=int, default=60, help="ssh 超时秒数（默认 60）")
    pd.set_defaults(func=cmd_drain_check)

    pda = sub.add_parser("drain-archive", help="把预约主机产物迁移到本地目录并生成清单")
    pda.add_argument("--host", required=True, help="主机档案名")
    pda.add_argument("--dest", required=True, help="本地归档目录（如 experiments/<date>_<host>-drain/raw）")
    pda.add_argument("--run-glob", default="jepa_*", help="/root/autodl-tmp 下 run 目录 glob（默认 jepa_*）")
    pda.add_argument("--logs", dest="logs", action="store_true", default=True, help="归档 /root/tf-logs（默认开）")
    pda.add_argument("--no-logs", dest="logs", action="store_false", help="跳过 /root/tf-logs")
    pda.add_argument("--runs", dest="runs", action="store_true", default=True, help="归档 run 目录（默认开）")
    pda.add_argument("--no-runs", dest="runs", action="store_false", help="跳过 run 目录")
    pda.add_argument("--repo", dest="repo", action="store_true", default=True, help="归档 /root/JEPA 源码（默认开）")
    pda.add_argument("--no-repo", dest="repo", action="store_false", help="跳过源码快照")
    pda.add_argument("--allow-active", action="store_true", help="存在 active 租约时仍归档（可能拷到半成品）")
    pda.add_argument("--dry-run", action="store_true", help="只打印 rsync 命令，不实际传输")
    pda.add_argument("--timeout", type=int, default=120, help="ssh 超时秒数（默认 120）")
    pda.set_defaults(func=cmd_drain_archive)
    return p


def main():
    args = build_parser().parse_args()
    with Registry(args.registry) as reg:
        args.func(reg, args)


if __name__ == "__main__":
    main()
