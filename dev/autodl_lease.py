#!/usr/bin/env python3
"""AutoDL 主机租约登记表：记录「哪个实验正在哪台远程主机上跑」，实验结束即释放。

为什么需要：`.env.autodl` 支持多台主机且**不设默认值**，Agent 每次用远程必须先显式选机；
多机并行时还需要一个共享事实源回答「这台机器现在是否空闲」，避免两个 Agent 同时抢同一张卡。
租约写入仓库本地 `.trae/autodl/registry.json`（`.trae/` 已被 .gitignore 忽略，不进版本库、
不写进报告）。

用法：
    python dev/autodl_lease.py list
    python dev/autodl_lease.py acquire --host westb4090 --experiment c301-align-smoke \
        --run jepa_0.3b_c301 --log /root/tf-logs/jepa --ttl-hours 12
    python dev/autodl_lease.py release --id L0003
    python dev/autodl_lease.py release --experiment c301-align-smoke
    python dev/autodl_lease.py status --id L0003
    python dev/autodl_lease.py list --all --json

约定：
- 一台主机同一时间只允许一条 active 租约（单卡即单实验）。`acquire` 遇到占用直接失败并报出
  占用方；确认对方已死可用 `release --id` 清掉，不要凭猜测换机。
- 租约带 TTL（默认 12h，`--ttl-hours` 可调）。过期租约记为 stale，不再占机，但保留在历史里，
  由人确认后 release。
- 实验结束（含失败、中止）必须 release，只登记 `released_at`，不删除历史。
- 主机档案从 `.env.autodl` 的 `AUTODL_<PROFILE>_HOST` 行解析，本脚本不硬编码任何主机。
"""

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENV = REPO / ".env.autodl"
DEFAULT_REGISTRY = REPO / ".trae" / "autodl" / "registry.json"
DEFAULT_TTL_HOURS = 12.0
HOST_RE = re.compile(r"^\s*export\s+AUTODL_([A-Za-z0-9]+)_HOST=(.+?)\s*$")
ACTIVE, EXPIRED, RELEASED = "active", "expired", "released"


def _now():
    return dt.datetime.now().astimezone()


def _iso(t):
    return t.isoformat(timespec="seconds")


def _parse_ts(s):
    return dt.datetime.fromisoformat(s) if s else None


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


class Registry:
    """带文件锁的租约表；读改写都在同一把锁内完成，避免并发 Agent 互相覆盖。"""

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
            return {"version": 1, "next_id": 1, "leases": []}
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        blob.setdefault("version", 1)
        blob.setdefault("next_id", 1)
        blob.setdefault("leases", [])
        return blob


def cmd_list(reg, args):
    hosts = parse_hosts(args.env)
    t = _now()
    rows = list(reg.data["leases"])
    if not args.all:
        rows = [x for x in rows if lease_state(x, t) != RELEASED]
    if args.json:
        print(json.dumps({
            "next_id": reg.data["next_id"],
            "hosts": hosts,
            "leases": [dict(x, state=lease_state(x, t)) for x in rows],
        }, ensure_ascii=False, indent=2))
        return

    print(f"主机档案（{args.env}）：{', '.join(hosts) if hosts else '（未找到，请检查 .env.autodl）'}")
    print(f"租约表：{reg.path}\n")
    print(f"{'host':<12} {'state':<8} {'lease':<7} {'experiment':<24} {'run':<22} "
          f"{'started':<20} {'ttl':>5}  log")
    known = list(hosts)
    for name in sorted({x["host"] for x in reg.data["leases"]} - set(known)):
        known.append(name)
    for name in known:
        live = [x for x in rows if x["host"] == name]
        if not live:
            print(f"{name:<12} {'free':<8} {'-':<7} {'-':<24} {'-':<22} {'-':<20} {'-':>5}  -")
            continue
        for lease in live:
            print(f"{name:<12} {lease_state(lease, t):<8} {lease['id']:<7} "
                  f"{lease.get('experiment') or '-':<24} {lease.get('run') or '-':<22} "
                  f"{lease.get('started_at') or '-':<20} {lease.get('ttl_hours', '-'):>5}  "
                  f"{lease.get('log') or '-'}")
    if not args.all:
        print("\n（stale = 超过 TTL 未释放；确认后可 release。--all 查看已释放历史）")


def cmd_acquire(reg, args):
    hosts = parse_hosts(args.env)
    t = _now()
    host = args.host.lower()
    if not hosts:
        sys.exit(f"未在 {args.env} 找到任何实例档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    if host not in hosts:
        sys.exit(f"未知主机档案 '{args.host}'；可选：{', '.join(hosts)}")
    busy = [x for x in reg.data["leases"] if x["host"] == host and lease_state(x, t) == ACTIVE]
    if busy:
        b = busy[0]
        others = ", ".join(h for h in hosts if h != host) or "（无其他档案）"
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


def cmd_status(reg, args):
    t = _now()
    for lease in _select(reg, args, t):
        print(json.dumps(dict(lease, state=lease_state(lease, t)), ensure_ascii=False, indent=2))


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
    return p


def main():
    args = build_parser().parse_args()
    with Registry(args.registry) as reg:
        args.func(reg, args)


if __name__ == "__main__":
    main()
