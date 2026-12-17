#!/usr/bin/env python3
"""AutoDL 主机租约登记表：记录「哪个实验正在哪台远程主机上跑」，实验结束即释放。

为什么需要：`.env.autodl` 支持多台主机且**不设默认值**，Agent 每次用远程必须先显式选机；
多机并行时还需要一个共享事实源回答「这台机器现在是否空闲」，避免两个 Agent 同时抢同一张卡。
租约与主机状态写入仓库本地 `.trae/autodl/registry.json`（`.trae/` 已被 .gitignore 忽略，
不进版本库、不写进报告）。

用法：
    # —— 登记 / 改写 / 续租 / 释放 ——
    python dev/autodl_lease.py list
    python dev/autodl_lease.py acquire --host westb4090 --experiment c301-align-smoke \
        --run jepa_0.3b_c301 --log /root/tf-logs/jepa --eta-hours 1.5
    python dev/autodl_lease.py acquire --host any --experiment c301-align-smoke ...  # 自动择机
    python dev/autodl_lease.py amend --id L0003 --run new_run_name --eta-hours 1.0  # 改字段不换 id
    python dev/autodl_lease.py renew --id L0003                # 心跳（实验仍在跑）
    python dev/autodl_lease.py renew --id L0003 --eta-hours 2.5 # 心跳 + 顺延 ETA
    python dev/autodl_lease.py release --id L0003 [--reason "..."]
    python dev/autodl_lease.py status --id L0003
    python dev/autodl_lease.py list --all --json
    python dev/autodl_lease.py stats [--json] [--days 7]
    python dev/autodl_lease.py prune --keep-days 14 --dry-run

    # —— 存活核验（以远端进程为证据，可自动回收孤儿租约）——
    python dev/autodl_lease.py verify --id L0003
    python dev/autodl_lease.py verify --host westb4090
    python dev/autodl_lease.py verify --all

    # —— 把租约生命周期绑定到命令（自动心跳 + 退出结算）——
    python dev/autodl_lease.py run --host westb4090 --experiment c301-align-smoke \
        --run jepa_0.3b_c301 --log /root/tf-logs/jepa --eta-hours 1.5 -- \
        python dev/monitor_remote.py 300 jepa_0.3b_c301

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
  同一 `--experiment` 在别的机器上仍 active 时默认拒绝（避免同名实验双开烧两张卡），
  确需并行加 `--parallel`。
- 租约分 `mode`：`run` 由 `run` 包装器托管、有周期心跳；`manual` 是对话里手工
  acquire/release，**没有心跳**（历史记录全部属于这一类）。心跳失联规则只作用于
  `run` 租约，manual 租约以 ETA 为生命周期依据，不会被「30min 没续租」误判。
- `acquire` 必须给 `--eta-hours`（预估完成时间）。租约 TTL 默认 = ETA + 1h，不再固定 12h；
  显式 `--ttl-hours` 时不得早于 ETA。ETA 只是「该来看一眼」的触发点，不是释放依据：
  实验超时并不等于结束。
- 健康状态由 `list` 离线展示（不联网）：
    active     租约有效、ETA 未过、心跳新鲜；
    overdue    超过 ETA，触发核验，但不自动判定结束；
    owner_lost `run` 租约心跳超过 30min 未续，或托管进程已退出（manual 租约不适用）；
    abandoned  超过 TTL，不再阻塞 acquire，但 acquire 会先探测远端避免双开。
- `renew` / `run` 续心跳，**同时把 TTL 滑动到「现在 + 1h」**：只要 owner 还活着，
  租约就一直阻塞；TTL 只用来淘汰「没人续租也没人释放」的孤儿。
- 孤儿租约的最终判据是 `verify` 的远端证据（GPU 计算进程 / 非系统 python 任务 /
  最近产物写入）。`owner_lost`、`abandoned`，以及 **manual 租约的 `overdue`**，
  在两次 idle 观测间隔 ≥ grace（默认 5min）后才自动回收，写
  `released_reason=reaped_idle` 与探测证据；`overdue` 但心跳新鲜（`run` 租约）说明
  owner 还在续租，不得仅凭超 ETA 抢机；`unreachable`（关机 / 网络抖动）永不自动回收。
- 实验结束（含失败、中止）必须 release / 由 run 结算，只登记 `released_at`，不删除历史。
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
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENV = REPO / ".env.autodl"
DEFAULT_REGISTRY = REPO / ".trae" / "autodl" / "registry.json"
DEFAULT_ETA_SLACK_HOURS = 1.0
DEFAULT_ETA_HOURS = 1.0
DEFAULT_HEARTBEAT_STALE_HOURS = 0.5
DEFAULT_REAP_GRACE_MINUTES = 5.0
DEFAULT_PROBE_TIMEOUT = 30
DEFAULT_PROBE_BACKOFF_MAX = 600.0
DEFAULT_HEARTBEAT_INTERVAL = 60  # run 包装器本地续心跳的秒数
DEFAULT_RECENT_WRITE_MINUTES = 10  # 产物在此窗口内有写入即视为在跑（防误回收）
# 少于该年龄的 python 进程视为可能仍在启动/加载，不直接归类为 stale_python。
STALE_PYTHON_MIN_AGE_SECONDS = 120.0
CPU_ACTIVE_RATIO = 0.01  # 单进程累计/增量 CPU 至少占 1% 单核才算活动
CPU_ACTIVE_MIN_DELTA_SECONDS = 0.5
STALE_PYTHON_ALERT_MINUTES = 30.0  # 长期 stale_python 租约告警阈值
# acquire 失败时用区分退出码，便于 shell 里 `|| 试下一台`
EXIT_BUSY, EXIT_RESERVED, EXIT_UNREACHABLE, EXIT_NEED_PROBE, EXIT_DUPLICATE = 10, 11, 12, 13, 14
EXIT_QUEUE_BACKLOG = 15
HOST_RE = re.compile(r"^\s*export\s+AUTODL_([A-Za-z0-9]+)_HOST=(.+?)\s*$")
PROFILE_RE = re.compile(r"^\s*export\s+AUTODL_([A-Za-z0-9]+)_(HOST|PORT|USER|KEY)=(.*?)\s*$")
ACTIVE, OVERDUE, OWNER_LOST, ABANDONED, RELEASED = (
    "active", "overdue", "owner_lost", "abandoned", "released")
SUSPECT = (OVERDUE, OWNER_LOST, ABANDONED)
RESERVED = "reserved_release"


def _die(code, msg):
    """失败退到 stderr，并带可判别的退出码。"""
    print(msg, file=sys.stderr)
    sys.exit(code)


def _now():
    return dt.datetime.now().astimezone()


def _iso(t):
    return t.isoformat(timespec="seconds")


def _parse_ts(s):
    return dt.datetime.fromisoformat(s) if s else None


def _age_str(seconds):
    """把秒数压成 3m / 2.5h 这类紧凑显示。"""
    if seconds is None or seconds < 0:
        return "-"
    minutes = seconds / 60.0
    if minutes < 90:
        return f"{minutes:.0f}m"
    return f"{minutes / 60.0:.1f}h"


def _probe_cmd(log_path):
    """构造远端探测命令；log_path 存在时顺带取最新产物时间，用于判断是否有写入活动。

    python 进程只统计真实解释器：排除 zombie、shell 包装进程（如 `bash -c ... python`）
    与 jupyter/tensorboard 等系统服务，并输出 PID、进程年龄与累计 CPU 秒数，供
    _classify_probe 用 CPU 增量/进程年龄区分 busy_gpu / busy_cpu / stale_python / idle。
    """
    py_ps = (
        "ps -eo pid=,stat=,etimes=,times=,comm=,args= 2>/dev/null | "
        "awk '$2 !~ /^Z/ && $5 ~ /^python/ && $0 !~ /jupyter|tensorboard|<defunct>/ {"
        " pid=$1; et=$3; tm=$4; line=$0;"
        " sub(/^[ \\t]*[^ \\t]+[ \\t]+[^ \\t]+[ \\t]+[^ \\t]+[ \\t]+[^ \\t]+[ \\t]+[^ \\t]+[ \\t]+/, \"\", line);"
        " print pid \"\\t\" et \"\\t\" tm \"\\t\" substr(line, 1, 200) }'"
    )
    parts = [
        "date -Iseconds",
        "hostname",
        "now=$(date +%s); echo now_epoch=$now",
        "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo NO_GPU",
        "printf 'compute_apps='; nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .",
        f"PYPS=$({py_ps}); "
        "printf 'py_procs=%s\\n' \"$(printf '%s\\n' \"$PYPS\" | grep -c . || true)\"; "
        "printf 'py_cpu_seconds='; printf '%s\\n' \"$PYPS\" | awk -F '\\t' '{s+=$3} END {printf \"%.2f\\n\", s+0}'; "
        "printf '%s\\n' \"$PYPS\" | head -5 | while IFS= read -r l; do "
        "[ -n \"$l\" ] && printf 'py_proc=%s\\n' \"$l\"; done; true",
        "printf 'disk=%s\\n' \"$(df -h /root/autodl-tmp 2>/dev/null | tail -1)\"",
    ]
    log = (log_path or "").strip()
    if log:
        q = shlex.quote(log)
        parts.append(
            f"if [ -d {q} ]; then find {q} -maxdepth 2 -type f -printf '%T@ %p\\n' "
            f"| sort -n | tail -1 | sed 's/^/latest_file=/'; fi"
        )
    return "; ".join(parts)


def _parse_probe_output(out):
    """解析远端探测输出；兼容旧格式（只有 py_procs 计数、无 py_proc 明细）。"""
    info = {
        "compute_apps": 0,
        "py_procs": 0,
        "py_cpu_seconds": 0.0,
        "py_processes": [],
        "latest_file": "",
        "latest_file_age_min": None,
        "disk": "",
        "recent_write": False,
    }
    now_epoch = None
    raw_py = []
    for line in out.splitlines():
        if line.startswith("compute_apps="):
            info["compute_apps"] = int(re.sub(r"\D", "", line) or 0)
        elif line.startswith("py_procs="):
            info["py_procs"] = int(re.sub(r"\D", "", line) or 0)
        elif line.startswith("py_cpu_seconds="):
            m = re.search(r"[-+]?\d+(?:\.\d+)?", line)
            info["py_cpu_seconds"] = float(m.group(0)) if m else 0.0
        elif line.startswith("py_proc="):
            rest = line[len("py_proc="):]
            fields = rest.split("\t")
            if len(fields) < 3:
                continue
            try:
                pid = int(fields[0].strip())
                etimes = float(fields[1].strip() or 0)
                cpu_s = float(fields[2].strip() or 0)
            except ValueError:
                continue
            args = fields[3].strip()[:200] if len(fields) > 3 else ""
            raw_py.append({"pid": pid, "etimes": etimes, "cpu_s": cpu_s, "args": args})
        elif line.startswith("now_epoch="):
            now_epoch = float(re.sub(r"[^\d.]", "", line) or 0)
        elif line.startswith("disk="):
            info["disk"] = line[len("disk="):].strip()
        elif line.startswith("latest_file="):
            rest = line[len("latest_file="):].strip()
            head, _, path = rest.partition(" ")
            info["latest_file"] = path.strip()
            if head.replace(".", "", 1).isdigit() and now_epoch:
                info["latest_file_age_min"] = round((now_epoch - float(head)) / 60.0, 1)
    info["py_processes"] = raw_py
    if raw_py:
        if not info["py_procs"]:
            info["py_procs"] = len(raw_py)
        if not info["py_cpu_seconds"]:
            info["py_cpu_seconds"] = round(sum(p["cpu_s"] for p in raw_py), 2)
    info["recent_write"] = bool(
        info["latest_file_age_min"] is not None
        and info["latest_file_age_min"] <= DEFAULT_RECENT_WRITE_MINUTES
    )
    return info


def _python_active(info, prev_probe=None):
    """按 CPU 时间增量（有上一次同 PID 探测）或累计 CPU/进程年龄估计 python 是否在干活。"""
    procs = info.get("py_processes") or []
    count = int(info.get("py_procs") or len(procs))
    if count <= 0:
        return False
    if not procs:
        # 旧格式仅有计数且无法辨别进程年龄/CPU：保守视为活动。
        return True
    now = _parse_ts(info.get("at"))
    prev_probe = prev_probe or {}
    prev_procs = {}
    for p in prev_probe.get("py_processes") or []:
        try:
            prev_procs[int(p.get("pid"))] = p
        except (TypeError, ValueError):
            continue
    prev_at = _parse_ts(prev_probe.get("at"))
    for p in procs:
        pid = p.get("pid")
        cpu = float(p.get("cpu_s") or 0.0)
        age = float(p.get("etimes") or 0.0)
        if pid in prev_procs and prev_at is not None and now is not None:
            prev_cpu = float(prev_procs[pid].get("cpu_s") or 0.0)
            elapsed = max((now - prev_at).total_seconds(), 1.0)
            delta = max(cpu - prev_cpu, 0.0)
            if delta >= max(CPU_ACTIVE_MIN_DELTA_SECONDS, CPU_ACTIVE_RATIO * elapsed):
                return True
            if age < STALE_PYTHON_MIN_AGE_SECONDS:
                return True
        else:
            if age < STALE_PYTHON_MIN_AGE_SECONDS:
                return True
            if age > 0 and cpu / age >= CPU_ACTIVE_RATIO:
                return True
    return False


def _classify_probe(info, prev_probe=None):
    """按主证据判定探测结论：GPU 计算 > 最近产物写入 > CPU 型 python 活动；否则 stale_python/idle。"""
    info = dict(info)
    info["py_active"] = _python_active(info, prev_probe)
    if info.get("compute_apps", 0) > 0:
        info["verdict"] = "busy_gpu"
        info["busy_reason"] = "gpu_compute"
    elif info.get("recent_write"):
        info["verdict"] = "busy_cpu"
        info["busy_reason"] = "recent_write"
    elif info.get("py_procs", 0) > 0:
        if info["py_active"]:
            info["verdict"] = "busy_cpu"
            info["busy_reason"] = "python_cpu"
        else:
            info["verdict"] = "stale_python"
            info["busy_reason"] = "stale_python"
    else:
        info["verdict"] = "idle"
        info["busy_reason"] = ""
    return info


def _probe_is_busy(probe):
    return (probe or {}).get("verdict") in ("busy", "busy_gpu", "busy_cpu")


def _probe_is_idle(probe):
    return (probe or {}).get("verdict") in ("idle", "stale_python")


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
    """阻塞语义：只有 active 占机；abandoned 不再阻塞 acquire。"""
    if lease.get("released_at"):
        return RELEASED
    exp = _parse_ts(lease.get("expires_at"))
    if exp is not None and t > exp:
        return ABANDONED
    return ACTIVE


def _heartbeat_at(lease):
    return _parse_ts(lease.get("heartbeat_at") or lease.get("started_at"))


def _heartbeat_age(lease, t):
    hb = _heartbeat_at(lease)
    return None if hb is None else (t - hb).total_seconds()


def _is_managed(lease):
    """run 托管租约才有心跳；历史记录与手工租约一律按 manual 处理。"""
    return (lease.get("mode") or "manual") == "run"


def lease_health(lease, t):
    """展示 / 核验语义：区分超时、owner 失联与彻底过期，供其他 Agent 判断该等还是该查。

    心跳失联只对 `run` 托管租约成立：manual 租约在对话里 acquire，根本不会 renew，
    若也按 30min 判 owner_lost，会把大量仍在跑的实验误标成失联。
    """
    if lease.get("released_at"):
        return RELEASED
    exp = _parse_ts(lease.get("expires_at"))
    if exp is not None and t > exp:
        return ABANDONED
    if lease.get("owner_exited_at"):
        return OWNER_LOST
    if _is_managed(lease):
        hb_age = _heartbeat_age(lease, t)
        if hb_age is not None and hb_age > DEFAULT_HEARTBEAT_STALE_HOURS * 3600:
            return OWNER_LOST
    eta = _parse_ts(lease.get("expected_done_at"))
    if eta is not None and t > eta:
        return OVERDUE
    return ACTIVE


def lease_reapable(lease, health):
    """哪些健康状态允许在两次 idle 观测后自动回收。

    manual 租约没有心跳，过 ETA 后唯一的判据就是远端证据，因此把它的 overdue 也算进来；
    `run` 租约过 ETA 但心跳新鲜时，owner 显然还活着，不能抢机。
    """
    if health in (OWNER_LOST, ABANDONED):
        return True
    return health == OVERDUE and not _is_managed(lease)


def _reservation(reg, host):
    return (reg.data.get("reservations") or {}).get(host)


def _session_id():
    return os.environ.get("TRAE_CHAT_SESSION_ID", "") or "unknown"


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
            return {"version": 3, "next_id": 1, "leases": [], "reservations": {}}
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        blob.setdefault("version", 3)
        blob.setdefault("next_id", 1)
        blob.setdefault("leases", [])
        blob.setdefault("reservations", {})
        return blob


def _release(lease, t, reason, note=""):
    """统一的释放写入；返回是否真的发生了状态变化。"""
    if lease.get("released_at"):
        return False
    lease["released_at"] = _iso(t)
    lease["released_reason"] = reason
    lease["released_by"] = _session_id()
    if note:
        lease["released_note"] = note
    return True


def _probe_remote(profile, log_path, timeout, prev_probe=None):
    """SSH 探测远端是否有实验在跑；只用于 verify / acquire 的可疑租约。"""
    try:
        proc = subprocess.run(_ssh_prefix(profile) + [_probe_cmd(log_path)],
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"at": _iso(_now()), "verdict": "unreachable", "detail": f"探测超时（{timeout}s）"}
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        return {"at": _iso(_now()), "verdict": "unreachable",
                "detail": (out or f"ssh 返回 {proc.returncode}").splitlines()[-1][:300]}
    info = _parse_probe_output(out)
    info["at"] = _iso(_now())
    return _classify_probe(info, prev_probe)


def _probe_note(probe):
    if not probe:
        return "-"
    verdict = probe.get("verdict")
    if verdict == "unreachable":
        return f"unreachable（{probe.get('detail') or '-'}）"
    text = (f"{verdict} compute_apps={probe.get('compute_apps')} "
            f"py_procs={probe.get('py_procs')}")
    if probe.get("busy_reason"):
        text += f" reason={probe['busy_reason']}"
    if probe.get("py_procs") and probe.get("py_cpu_seconds") is not None:
        text += f" py_cpu={float(probe['py_cpu_seconds']):.1f}s"
    age = probe.get("latest_file_age_min")
    if age is not None:
        text += f" 最近写入={age}m ago"
    if probe.get("recent_write"):
        text += "（视为在跑）"
    return text


def _settle_probe(reg, lease, probe, grace_minutes, allow_reap=True, save=True):
    """把一次探测结果写入租约；idle/stale_python 连续超过 grace 时自动回收。

    返回 (outcome, idle_minutes)：outcome ∈ busy / unreachable / idle_pending / reaped。
    stale_python 表示只剩没有 CPU/产物活动的遗留 python 进程，按 idle 证据推进回收，
    同时交给调用方按 STALE_PYTHON_ALERT_MINUTES 决定是否告警。
    """
    t = _now()
    lease["probe"] = probe
    lease["probe_at"] = probe.get("at")
    if probe.get("verdict") == "unreachable":
        lease["probe_fail_streak"] = int(lease.get("probe_fail_streak") or 0) + 1
        if save:
            reg.save()
        return "unreachable", None
    lease["probe_fail_streak"] = 0
    if _probe_is_busy(probe):
        lease["idle_since"] = None
        lease["stale_since"] = None
        lease["stale_alerted_at"] = None
        if save:
            reg.save()
        return "busy", None
    if probe.get("verdict") == "stale_python":
        if not lease.get("stale_since"):
            lease["stale_since"] = _iso(t)
    else:
        lease["stale_since"] = None
        lease["stale_alerted_at"] = None
    lease["idle_since"] = lease.get("idle_since") or _iso(t)
    idle_min = (t - _parse_ts(lease["idle_since"])).total_seconds() / 60.0
    if allow_reap and idle_min >= grace_minutes:
        _release(lease, t, "reaped_idle")
        lease["released_note"] = _probe_note(probe)
        if save:
            reg.save()
        return "reaped", idle_min
    if save:
        reg.save()
    return "idle_pending", idle_min


def _duration_min(lease, t):
    """租约已持续（未释放按当下算）的分钟数。"""
    s = _parse_ts(lease.get("started_at"))
    if s is None:
        return None
    e = _parse_ts(lease.get("released_at")) or t
    return max((e - s).total_seconds() / 60.0, 0.0)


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
            "leases": [dict(x, state=lease_health(x, t), blocking=lease_state(x, t) == ACTIVE,
                            mode=x.get("mode") or "manual",
                            legacy="eta_hours" not in x,
                            duration_min=round(_duration_min(x, t) or 0.0, 1))
                       for x in rows],
        }, ensure_ascii=False, indent=2))
        return

    print(f"主机档案（{args.env}）：{', '.join(hosts) if hosts else '（未找到，请检查 .env.autodl）'}")
    print(f"租约表：{reg.path}\n")
    for host, res in sorted(reservations.items()):
        print(_reservation_banner(host, res))
        print()
    print(f"{'host':<12} {'state':<12} {'lease':<7} {'experiment':<24} {'run':<20} "
          f"{'eta':>7} {'hb':>6} {'dur':>6} {'started':<20}  log")
    known = list(hosts)
    for name in sorted({x["host"] for x in rows} - set(known)):
        known.append(name)
    for name in known:
        live = [x for x in rows if x["host"] == name]
        if not live:
            state = RESERVED if name in reservations else "free"
            print(f"{name:<12} {state:<12} {'-':<7} {'-':<24} {'-':<20} "
                  f"{'-':>7} {'-':>6} {'-':>6} {'-':<20}  -")
            continue
        for lease in live:
            health = lease_health(lease, t)
            eta_ts = _parse_ts(lease.get("expected_done_at"))
            eta_cell = "-" if not eta_ts else f"{(eta_ts - t).total_seconds() / 3600:+.1f}h"
            hb_cell = "-" if lease.get("released_at") else _age_str(_heartbeat_age(lease, t))
            dur_cell = _age_str((_duration_min(lease, t) or 0.0) * 60.0)
            tail = ""
            if args.all:
                tail = f"  reason={lease.get('released_reason') or '-'}"
            print(f"{name:<12} {health:<12} {lease['id']:<7} "
                  f"{lease.get('experiment') or '-':<24} {lease.get('run') or '-':<20} "
                  f"{eta_cell:>7} {hb_cell:>6} {dur_cell:>6} {lease.get('started_at') or '-':<20}  "
                  f"{lease.get('log') or '-'}{tail}")
    suspects = [x for x in rows if lease_health(x, t) in SUSPECT]
    if suspects:
        print()
        for lease in suspects:
            health = lease_health(lease, t)
            probe = lease.get("probe") or {}
            extra = ""
            if lease.get("owner_exited_at"):
                extra = f"  owner_exited={lease['owner_exited_at']}（{lease.get('owner_exit_reason') or '-'}）"
            if lease.get("idle_since"):
                extra += f"  idle_since={lease['idle_since']}"
            if probe:
                extra += f"  last_probe={_probe_note(probe)}"
            print(f"⚠ {lease['id']} {lease['host']} {health}"
                  f"（experiment={lease.get('experiment') or '-'}{extra}）")
            print(f"   → python dev/autodl_lease.py verify --id {lease['id']}"
                  f"   # 远端 idle 且间隔 ≥ grace 会自动回收")
    if not args.all:
        print("\n（active=在跑；overdue=超过 ETA 需核验；owner_lost=托管租约心跳超 30min 未续；"
              "abandoned=超 TTL 不再占机。manual 租约没有心跳，只按 ETA/TTL 判定。"
              "verify 以远端进程 + 产物写入为证据；owner_lost / abandoned，以及 manual 的 overdue，"
              "在 idle 两次后自动回收；run 租约 overdue 但心跳新鲜时不得抢机；unreachable 不自动回收。"
              "--all 查看已释放历史）")


def _block_message(host, lease, t, others):
    health = lease_health(lease, t)
    eta_ts = _parse_ts(lease.get("expected_done_at"))
    eta = "-" if not eta_ts else f"{eta_ts.isoformat(timespec='minutes')}（{(eta_ts - t).total_seconds() / 3600:+.1f}h）"
    mode = lease.get("mode") or "manual"
    return (
        f"主机 {host} 已被 {lease['id']} 占用（{health}, mode={mode}）："
        f"experiment={lease.get('experiment')} run={lease.get('run') or '-'}\n"
        f"  started={lease.get('started_at')} eta={eta} "
        f"hb={_age_str(_heartbeat_age(lease, t))} log={lease.get('log') or '-'}\n"
        f"  若确认实验已结束：`python dev/autodl_lease.py release --id {lease['id']}`；\n"
        f"  若 owner 疑似已退出：`python dev/autodl_lease.py verify --id {lease['id']}`"
        f"（远端 idle 两次后自动回收）；\n"
        f"  否则换一台：{others}"
    )


def _git_rev():
    """记录占机时的代码版本（短 sha + dirty），弥补 note 常年为空导致的可复现性缺口。"""
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if sha.returncode != 0:
            return ""
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return sha.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return ""


def _pick_host(reg, hosts, t):
    """--host any：按 .env 顺序返回第一台既没预约释放、也没有阻塞租约的主机。"""
    free, status = [], []
    for name in hosts:
        res = _reservation(reg, name)
        if res:
            status.append(f"{name}: reserved_release（{res.get('reason') or '-'}）")
            continue
        meta = (reg.data.get("hosts") or {}).get(name) or {}
        if not meta.get("enabled", True):
            status.append(f"{name}: disabled（registry 已停用；显式 --host 仍可使用）")
            continue
        active = [x for x in reg.data["leases"]
                  if x["host"] == name and lease_state(x, t) == ACTIVE]
        if active:
            lease = active[0]
            status.append(f"{name}: {lease['id']} {lease_health(lease, t)} "
                          f"{lease.get('experiment') or '-'}")
            continue
        free.append(name)
    if not free:
        _die(EXIT_BUSY, "没有空闲主机，全部被占用 / 预约：\n  " + "\n  ".join(status))
    return free[0]


def _log_hint(experiment, log):
    """log 与 experiment 编号不一致时提醒，避免 verify 拿错目录做证据。"""
    ids = re.findall(r"c\d{3}", (experiment or "").lower())
    if not ids or not log:
        return ""
    if any(i in log.lower() for i in ids):
        return ""
    return (f"提示：--log={log} 与 experiment={experiment} 的编号不一致，"
            f"verify 会用该目录的最近写入判断是否在跑。")


def _median_lease_minutes(reg, host, t, limit=20):
    """该主机最近若干条已释放租约的时长中位数，用于校准 --eta-hours。"""
    done = [x for x in reg.data["leases"] if x["host"] == host and x.get("released_at")]
    done.sort(key=lambda x: x.get("started_at") or "", reverse=True)
    durs = sorted(d for d in (_duration_min(x, t) for x in done[:limit]) if d)
    return (len(durs), durs[len(durs) // 2]) if durs else (0, None)


def _host_recent_durations(reg, host, t, limit=20):
    done = [x for x in reg.data.get("leases", [])
            if x.get("host") == host and x.get("released_at")]
    done.sort(key=lambda x: x.get("started_at") or "", reverse=True)
    out = []
    for x in done[:limit]:
        d = _duration_min(x, t)
        if d is not None and d > 0:
            out.append(d)
    return out


def _eta_advice(reg, hosts, t, limit=20):
    """按主机最近已释放租约中位时长给出 ETA 建议（小时）与强提示依据。"""
    durations = []
    for h in hosts:
        durations.extend(_host_recent_durations(reg, h, t, limit=limit))
    if not durations:
        return {"hosts": list(hosts), "samples": 0, "median_min": None,
                "suggested_hours": None}
    durations.sort()
    med = durations[len(durations) // 2]
    raw = max(0.25, min(4.0, med / 60.0 * 1.5))
    suggested = math.ceil(raw / 0.25) * 0.25
    return {"hosts": list(hosts), "samples": len(durations),
            "median_min": med, "suggested_hours": round(suggested, 2)}


def _eta_advice_text(advice):
    if not advice or advice.get("suggested_hours") is None:
        return ""
    hosts = ",".join(advice.get("hosts") or []) or "-"
    return (f"ETA 建议：{hosts} 最近 {advice['samples']} 条已释放租约中位 "
            f"{advice['median_min']:.1f}min，可参考 --eta-hours {advice['suggested_hours']:g}")


def _eta_overstatement_warning(eta_hours, advice):
    if not advice or advice.get("median_min") is None:
        return ""
    med_h = advice["median_min"] / 60.0
    if eta_hours <= max(med_h * 3.0, med_h + 0.5):
        return ""
    return (f"⚠ --eta-hours={eta_hours:g}h 明显高于最近中位时长 "
            f"{advice['median_min']:.1f}min；{_eta_advice_text(advice)}"
            f"（ETA 只是 overdue 探测触发点，过长会推迟僵尸租约回收；长跑可忽略）")


def _resolve_eta_hours(reg, hosts, t, requested, label="主机"):
    """把显式/缺省 ETA 解析为小时数，并打印建议或强提示。"""
    advice = _eta_advice(reg, hosts, t)
    hint = _eta_advice_text(advice)
    if requested is None:
        eta_hours = advice.get("suggested_hours") or DEFAULT_ETA_HOURS
        prefix = f"{hint}；" if hint else ""
        print(f"{prefix}未指定 --eta-hours，按{label}最近租约取默认 {eta_hours:g}h",
              file=sys.stderr)
        return float(eta_hours)
    if requested <= 0:
        _die(2, "--eta-hours 必须为正数（预估完成时间）")
    eta_hours = float(requested)
    if hint:
        print(hint, file=sys.stderr)
    warning = _eta_overstatement_warning(eta_hours, advice)
    if warning:
        print(warning, file=sys.stderr)
    return eta_hours


def make_lease(reg, host, experiment, run="", log="", note="", eta_hours=1.0,
               ttl_hours=None, mode="manual", taken_over=None, t=None,
               queue_job=""):
    """在已持有的 Registry 锁内追加一条租约（不 save，由调用方统一落盘）。"""
    t = t or _now()
    if ttl_hours is None:
        ttl_hours = eta_hours + DEFAULT_ETA_SLACK_HOURS
    lease = {
        "id": f"L{int(reg.data['next_id']):04d}",
        "host": host,
        "experiment": experiment,
        "run": run or "",
        "log": log or "",
        "note": note or "",
        "mode": mode,
        "code_rev": _git_rev(),
        "acquired_by": _session_id(),
        "started_at": _iso(t),
        "eta_hours": eta_hours,
        "expected_done_at": _iso(t + dt.timedelta(hours=eta_hours)),
        "heartbeat_at": _iso(t),
        "renew_count": 0,
        "ttl_hours": ttl_hours,
        "expires_at": _iso(t + dt.timedelta(hours=ttl_hours)),
        "released_at": None,
        "released_reason": None,
        "released_by": None,
        "taken_over_from": list(taken_over or []),
        "idle_since": None,
        "probe": None,
    }
    if queue_job:
        lease["queue_job"] = queue_job
    reg.data["next_id"] = int(reg.data["next_id"]) + 1
    reg.data["leases"].append(lease)
    return lease


def _acquire_impl(_reg, args, mode="manual"):
    """校验并写入一条新租约；可疑旧租约先做远端核验，idle 达标则回收后接管。

    mode=run 表示由 `run` 包装器托管（会有周期心跳），manual 表示对话里手工占机。
    远端探测在 registry 锁外执行，只在读取状态 / 写入结算时短暂持锁。
    """
    hosts = parse_hosts(args.env)
    if not hosts:
        _die(2, f"未在 {args.env} 找到任何实例档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    host = None
    eta_hours = None
    ttl = None
    others = ""
    taken_over = []
    while True:
        suspect = None
        with Registry(args.registry) as reg:
            t = _now()
            if host is None:
                if args.host.lower() == "any":
                    queued = sorted(
                        [j for j in (reg.data.get("queue") or {}).get("jobs", [])
                         if j.get("state") == "queued"],
                        key=lambda j: (j.get("submitted_at") or "", j.get("id") or ""))
                    if queued and not getattr(args, "allow_queue_bypass", False):
                        first = queued[0]
                        _die(EXIT_QUEUE_BACKLOG,
                             f"队列中有 {len(queued)} 个等待任务（队首 {first.get('id')} "
                             f"experiment={first.get('experiment')} host={first.get('host') or 'any'}）；"
                             f"acquire --host any 默认不插队。\n"
                             f"  请改用：python dev/autodl_queue.py queue submit --experiment {args.experiment} "
                             f"--run {args.run or '-'} --eta-hours {getattr(args, 'eta_hours', None) or '<小时>'} --wait\n"
                             f"  或指定具体 --host；确需直接插队加 --allow-queue-bypass。")
                    host = _pick_host(reg, hosts, t)
                    print(f"--host any 选中 {host}")
                else:
                    host = args.host.lower()
                    if host not in hosts:
                        _die(2, f"未知主机档案 '{args.host}'；可选：{', '.join(hosts)}")
            if eta_hours is None:
                eta_hours = _resolve_eta_hours(reg, [host], t, args.eta_hours,
                                               label=f"主机 {host} ")
                ttl = (args.ttl_hours if args.ttl_hours is not None
                       else eta_hours + DEFAULT_ETA_SLACK_HOURS)
                if ttl < eta_hours:
                    _die(2, f"--ttl-hours={ttl:g} 早于 --eta-hours={eta_hours:g}，TTL 不得短于 ETA")
            others = (", ".join(h for h in hosts
                                if h != host and not _reservation(reg, h))
                      or "（无其他可用档案）")
            res = _reservation(reg, host)
            if res:
                _die(
                    EXIT_RESERVED,
                    f"主机 {host} 已预约释放，禁止启动新实验。\n"
                    f"  预约人={res.get('by') or 'unknown'} at={res.get('created_at') or '-'} "
                    f"reason={res.get('reason') or '-'} deadline={res.get('deadline') or '-'}\n"
                    f"  正确做法：换一台主机（{others}）；或先用 "
                    f"`python dev/autodl_lease.py drain-check --host {host}` 核验、"
                    f"`drain-archive --host {host} --dest <本地目录>` 迁移产物，之后由预约人关机释放。\n"
                    f"  不得 release / cancel-release 别人的预约；确需取消由预约人执行，"
                    f"或用 `--force` 并在 note 中说明原因。"
                )
            dup = [x for x in reg.data["leases"]
                   if x["host"] != host and x.get("experiment") == args.experiment
                   and lease_state(x, t) != RELEASED]
            if dup and not getattr(args, "parallel", False):
                first = dup[0]
                _die(
                    EXIT_DUPLICATE,
                    f"experiment={args.experiment} 已在 {first['host']} 有未释放租约 {first['id']}"
                    f"（{lease_health(first, t)}）。同一实验跨机并行默认拒绝，避免白烧两张卡：\n"
                    f"  {first['id']} {first['host']} run={first.get('run') or '-'} "
                    f"eta={first.get('expected_done_at') or '-'}\n"
                    f"  先 `release --id {first['id']}`，或用不同 --experiment 区分臂；"
                    f"确需并行加 `--parallel`。"
                )
            hint = _log_hint(args.experiment, args.log or "")
            if hint:
                print(hint, file=sys.stderr)
            profiles = parse_profiles(args.env)
            active_or_suspect = [x for x in reg.data["leases"]
                                 if x["host"] == host and lease_state(x, t) != RELEASED]
            for lease_obj in active_or_suspect:
                health = lease_health(lease_obj, t)
                if health == ACTIVE:
                    _die(EXIT_BUSY, _block_message(host, lease_obj, t, others))
                profile = profiles.get(host)
                if not profile:
                    _die(2, f"租约 {lease_obj['id']} 处于 {health}，但 .env.autodl 缺少主机档案 {host}，"
                            f"无法核验远端；请先补档案或人工 release --id {lease_obj['id']}")
                suspect = {"id": lease_obj["id"], "health": health,
                           "log": lease_obj.get("log") or "",
                           "prev_probe": lease_obj.get("probe"),
                           "profile": profile}
                break
            if suspect is None:
                lease = make_lease(reg, host, args.experiment, run=args.run, log=args.log,
                                   note=args.note, eta_hours=eta_hours, ttl_hours=ttl,
                                   mode=mode, taken_over=taken_over, t=t)
                reg.save()
                return lease
        # 锁外远端探测，避免慢 ssh 阻塞 daemon / 其他租约操作。
        probe = _probe_remote(suspect["profile"], suspect["log"], args.probe_timeout,
                              prev_probe=suspect["prev_probe"])
        with Registry(args.registry) as reg:
            t2 = _now()
            lease_obj = next((x for x in reg.data["leases"] if x["id"] == suspect["id"]), None)
            if lease_obj is None or lease_obj.get("released_at"):
                continue
            health = lease_health(lease_obj, t2)
            reap_ok = lease_reapable(lease_obj, health)
            outcome, idle_min = _settle_probe(reg, lease_obj, probe, args.grace_minutes,
                                              allow_reap=reap_ok)
            if outcome == "busy":
                _die(EXIT_BUSY, f"主机 {host} 的旧租约 {suspect['id']}（{health}）远端仍在跑，"
                                f"拒绝接管以免双开：\n  {_probe_note(probe)}\n"
                                f"  等其自然结束，或确认归属后人工处理："
                                f"`python dev/autodl_lease.py verify --id {suspect['id']}`")
            if outcome == "unreachable":
                _die(EXIT_UNREACHABLE,
                     f"主机 {host} 的旧租约 {suspect['id']}（{health}）远端不可达，"
                     f"无法证明实验已结束，不自动回收：\n  {_probe_note(probe)}\n"
                     f"  先 `python dev/autodl_lease.py drain-check --host {host}` 核验，或换机：{others}")
            if outcome == "idle_pending":
                if not reap_ok:
                    _die(EXIT_NEED_PROBE,
                         f"旧租约 {suspect['id']}（{health}）远端 idle，但托管心跳仍新鲜"
                         f"（owner 可能还在跑），不自动回收：\n  {_probe_note(probe)}\n"
                         f"  等 owner `release` 或 `renew --eta-hours` 顺延；"
                         f"心跳过期（30min）后 acquire / verify 会自动回收。")
                wait = max(args.grace_minutes - (idle_min or 0.0), 0.0)
                _die(EXIT_NEED_PROBE,
                     f"旧租约 {suspect['id']}（{health}）已首次观测到远端 idle（{_probe_note(probe)}）。\n"
                     f"  为防误杀，需间隔 ≥{args.grace_minutes:g}min 的第二次 idle 才自动回收；"
                     f"约 {wait:.0f} 分钟后重跑 acquire，或先 `verify --id {suspect['id']}`。")
            print(f"已自动回收孤儿租约 {suspect['id']}（远端 idle ≥{args.grace_minutes:g}min，"
                  f"{_probe_note(probe)}）")
            taken_over.append(suspect["id"])


def cmd_acquire(_reg, args):
    lease = _acquire_impl(None, args, mode="manual")
    print(f"已占用 {lease['host']}：{lease['id']} experiment={lease['experiment']} "
          f"run={lease['run'] or '-'} code={lease.get('code_rev') or '-'}")
    print(f"  ETA={lease['expected_done_at']}（{lease['eta_hours']:g}h） "
          f"TTL={lease['expires_at']}（{lease['ttl_hours']:g}h）")
    if lease["taken_over_from"]:
        print(f"  接管自：{', '.join(lease['taken_over_from'])}")
    with Registry(args.registry) as reg:
        n, med = _median_lease_minutes(reg, lease["host"], _now())
    if med is not None:
        print(f"  参考：{lease['host']} 最近 {n} 条已释放租约中位时长 {med:.0f}min"
              f"（本次 ETA {lease['eta_hours']:g}h；ETA 只是「该来看一眼」的触发点）。")
    print(f"提醒：manual 租约没有心跳，只按 ETA/TTL 判定；实验期间可 `amend --id {lease['id']}` "
          f"改 run/log，结束（含失败/中止）执行 `release --id {lease['id']}`。"
          f"长跑或无人值守建议改用 run 包装器（自动心跳）。")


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
    reason = args.reason or "manual"
    _release(lease, t, reason)
    reg.save()
    print(f"已释放 {lease['host']}：{lease['id']} experiment={lease.get('experiment')} "
          f"run={lease.get('run') or '-'} reason={reason} 释放时间={lease['released_at']}")
    res = _reservation(reg, lease["host"])
    if res:
        print(f"注意：{lease['host']} 仍处于预约释放状态（{res.get('reason') or '-'}），"
              f"新实验依旧会被拒绝；关机释放完成后执行 "
              f"`python dev/autodl_lease.py cancel-release --host {lease['host']}`。")


def _slide_ttl(lease, t, min_hours=None):
    """心跳即「我还活着」：把 TTL 至少顺延到 现在 + slack，活着的租约才不会失去占机语义。"""
    want = t + dt.timedelta(hours=(DEFAULT_ETA_SLACK_HOURS if min_hours is None else min_hours))
    cur = _parse_ts(lease.get("expires_at"))
    if cur is not None and cur >= want:
        return False
    lease["expires_at"] = _iso(want)
    started = _parse_ts(lease.get("started_at"))
    if started:
        lease["ttl_hours"] = round((want - started).total_seconds() / 3600.0, 2)
    return True


def cmd_renew(reg, args):
    t = _now()
    lease = _select(reg, args, t)[0]
    if lease.get("released_at"):
        print(f"{lease['id']} 已于 {lease['released_at']} 释放（reason={lease.get('released_reason')}），"
              f"无需续租")
        return
    lease["heartbeat_at"] = _iso(t)
    lease["renew_count"] = int(lease.get("renew_count") or 0) + 1
    _slide_ttl(lease, t)
    if args.eta_hours is not None:
        if args.eta_hours <= 0:
            _die(2, "--eta-hours 必须为正数")
        lease["eta_hours"] = args.eta_hours
        lease["expected_done_at"] = _iso(t + dt.timedelta(hours=args.eta_hours))
        _slide_ttl(lease, t, args.eta_hours + DEFAULT_ETA_SLACK_HOURS)
    if args.note:
        lease["note"] = args.note
    reg.save()
    eta_ts = _parse_ts(lease.get("expected_done_at"))
    eta_text = "-" if not eta_ts else f"{lease['expected_done_at']}（{(eta_ts - t).total_seconds() / 3600:+.1f}h）"
    print(f"已续心跳 {lease['id']}：hb={lease['heartbeat_at']} renew_count={lease['renew_count']} "
          f"eta={eta_text} ttl_until={lease.get('expires_at') or '-'}")
    if not _is_managed(lease):
        print("提示：这条是 manual 租约（本来就没有心跳语义），如需长跑托管请用 run 包装器；"
              "ETA 过期后远端 idle 两次会被自动回收，仍在跑就用 --eta-hours 顺延。")
    if args.eta_hours is None and eta_ts is not None and t > eta_ts:
        print(f"⚠ 已超过 ETA；实验若仍在跑，请用 `renew --id {lease['id']} --eta-hours <小时>` 顺延，"
              f"否则尽快 release。")


def cmd_status(reg, args):
    t = _now()
    for lease in _select(reg, args, t):
        view = dict(lease, state=lease_health(lease, t))
        hb_age = _heartbeat_age(lease, t)
        view["heartbeat_age_minutes"] = None if hb_age is None else round(hb_age / 60.0, 1)
        print(json.dumps(view, ensure_ascii=False, indent=2))


def cmd_amend(reg, args):
    """改 run / log / note / ETA 而不换租约 id：同一实验的修正不该产生多条记录。"""
    t = _now()
    if not (args.run or args.log or args.note or args.eta_hours is not None):
        _die(2, "amend 至少改一项：--run / --log / --note / --eta-hours")
    lease = _select(reg, args, t)[0]
    if lease.get("released_at"):
        _die(2, f"{lease['id']} 已于 {lease['released_at']} 释放，无法 amend；请重新 acquire")
    changes = []
    if args.run:
        changes.append(f"run: {lease.get('run') or '-'} -> {args.run}")
        lease["run"] = args.run
    if args.log:
        hint = _log_hint(lease.get("experiment"), args.log)
        if hint:
            print(hint, file=sys.stderr)
        changes.append(f"log: {lease.get('log') or '-'} -> {args.log}")
        lease["log"] = args.log
    if args.note:
        changes.append(f"note: {lease.get('note') or '-'} -> {args.note}")
        lease["note"] = args.note
    if args.eta_hours is not None:
        if args.eta_hours <= 0:
            _die(2, "--eta-hours 必须为正数")
        lease["eta_hours"] = args.eta_hours
        lease["expected_done_at"] = _iso(t + dt.timedelta(hours=args.eta_hours))
        _slide_ttl(lease, t, args.eta_hours + DEFAULT_ETA_SLACK_HOURS)
        changes.append(f"eta: {lease['expected_done_at']}（{args.eta_hours:g}h）")
    lease["heartbeat_at"] = _iso(t)
    lease["amended_at"] = _iso(t)
    lease["amend_count"] = int(lease.get("amend_count") or 0) + 1
    reg.save()
    print(f"已改写 {lease['id']}（{lease['host']} {lease.get('experiment')}）：")
    for change in changes:
        print("  " + change)
    print(f"  id 不变，TTL 顺延到 {lease.get('expires_at')}，历史仍是一条记录。")


def cmd_stats(reg, args):
    """按主机汇总租约使用情况：占机时长、中位时长、短租约、回收次数、ETA 偏差。"""
    t = _now()
    rows = list(reg.data["leases"])
    if args.days:
        cutoff = t - dt.timedelta(days=args.days)
        rows = [x for x in rows if (_parse_ts(x.get("started_at")) or t) >= cutoff]
    hosts = parse_hosts(args.env)
    names = sorted({x["host"] for x in rows} | set(hosts))
    per = {}
    for name in names:
        live = [x for x in rows if x["host"] == name]
        done = [x for x in live if x.get("released_at")]
        durs = sorted(d for d in (_duration_min(x, t) for x in done) if d is not None)
        per[name] = {
            "leases": len(live),
            "released": len(done),
            "unreleased": len(live) - len(done),
            "busy_hours": round(sum(durs) / 60.0, 1),
            "median_min": round(durs[len(durs) // 2], 1) if durs else None,
            "under_60s": sum(1 for d in durs if d < 1.0),
            "reaped_idle": sum(1 for x in done if x.get("released_reason") == "reaped_idle"),
            "legacy": sum(1 for x in live if "eta_hours" not in x),
        }
    reasons = Counter(x.get("released_reason") or ("<none>" if x.get("released_at") else "unreleased")
                      for x in rows)
    by_exp = defaultdict(list)
    for x in rows:
        by_exp[x.get("experiment") or ""].append(x)
    rechurn = 0
    for items in by_exp.values():
        items.sort(key=lambda x: x.get("started_at") or "")
        for prev, nxt in zip(items, items[1:]):
            end, start = _parse_ts(prev.get("released_at")), _parse_ts(nxt.get("started_at"))
            if end and start and 0 <= (start - end).total_seconds() < 120:
                rechurn += 1
    ratios = sorted(_duration_min(x, t) / (float(x["eta_hours"]) * 60.0)
                    for x in rows
                    if x.get("released_at") and x.get("eta_hours") and _duration_min(x, t) is not None)
    eta = {"samples": len(ratios),
           "median_actual_over_eta": round(ratios[len(ratios) // 2], 3) if ratios else None}
    pending = []
    for x in rows:
        if x.get("released_at"):
            continue
        pending.append({"id": x["id"], "host": x["host"], "experiment": x.get("experiment"),
                        "age_min": round(_duration_min(x, t) or 0.0, 1),
                        "mode": x.get("mode") or "manual", "health": lease_health(x, t)})
    report = {"window_days": args.days, "total_leases": len(rows), "hosts": per,
              "release_reasons": dict(reasons), "rechurn_within_2min": rechurn,
              "eta_actual_over_eta": eta, "unreleased": pending}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    scope = f"最近 {args.days:g} 天" if args.days else "全部时间"
    print(f"租约统计（{scope}，共 {len(rows)} 条）\n")
    print(f"{'host':<12} {'leases':>6} {'busy_h':>7} {'median':>7} {'<60s':>5} "
          f"{'reaped':>6} {'legacy':>6}  unreleased")
    for name in names:
        s = per[name]
        med = "-" if s["median_min"] is None else f"{s['median_min']:.0f}m"
        print(f"{name:<12} {s['leases']:>6} {s['busy_hours']:>7.1f} {med:>7} "
              f"{s['under_60s']:>5} {s['reaped_idle']:>6} {s['legacy']:>6}  {s['unreleased']}")
    print(f"\n释放原因：{dict(reasons)}")
    print(f"同一 experiment 释放后 <2min 重开（可作为 amend 的替代对象）：{rechurn} 次")
    if eta["median_actual_over_eta"] is not None:
        print(f"ETA 校准：{eta['samples']} 条带 ETA 的租约，实际时长 / 声明 ETA 中位 = "
              f"{eta['median_actual_over_eta']:.2f}（<1 说明 ETA 系统性高估）")
    if pending:
        print("\n未释放：")
        for p in pending:
            print(f"  {p['id']} {p['host']:<12} {p['mode']:<7} {p['health']:<11} "
                  f"age={p['age_min']:.0f}m  {p['experiment'] or '-'}")


def cmd_prune(reg, args):
    """清理很旧的已释放记录，避免 --all 变成噪声；默认只报告不写。"""
    t = _now()
    cutoff = t - dt.timedelta(days=args.keep_days)
    keep, drop = [], []
    for x in reg.data["leases"]:
        rel = _parse_ts(x.get("released_at"))
        (drop if rel and rel < cutoff else keep).append(x)
    if not drop:
        print(f"没有早于 {cutoff.isoformat(timespec='minutes')} 的已释放记录")
        return
    print(f"可删除 {len(drop)} 条已释放记录（{drop[0]['id']}..{drop[-1]['id']}，"
          f"释放早于 {cutoff.isoformat(timespec='minutes')}），保留 {len(keep)} 条")
    if args.dry_run:
        print("dry-run：未写入；去掉 --dry-run 才真正删除。")
        return
    reg.data["leases"] = keep
    reg.save()
    print("已写入。next_id 不回退，新租约继续用新编号。")


def cmd_verify(_reg, args):
    """以远端进程为证据核验租约，并按规则自动回收孤儿租约（网络探测不持锁）。"""
    t = _now()
    with Registry(args.registry) as reg:
        if args.all:
            targets = [x for x in reg.data["leases"] if lease_state(x, t) != RELEASED]
        elif args.host:
            targets = [x for x in reg.data["leases"]
                       if x["host"] == args.host.lower() and lease_state(x, t) != RELEASED]
        else:
            targets = [x for x in _select(reg, args, t) if lease_state(x, t) != RELEASED]
        snapshots = [dict(x) for x in targets]
    if not snapshots:
        print("没有需要核验的未释放租约")
        return
    profiles = parse_profiles(args.env)
    for snap in snapshots:
        lease_id = snap["id"]
        health = lease_health(snap, t)
        profile = profiles.get(snap["host"])
        print(f"== {lease_id} {snap['host']} health={health} "
              f"experiment={snap.get('experiment') or '-'} "
              f"hb={_age_str(_heartbeat_age(snap, t))}")
        if not profile:
            print(f"   [skip] .env.autodl 缺少主机档案 {snap['host']}，无法探测")
            continue
        probe = _probe_remote(profile, snap.get("log") or "", args.timeout,
                              prev_probe=snap.get("probe"))
        # 只有 owner 已失联（托管租约心跳过期 / 超 TTL，或 manual 租约超 ETA）才允许自动回收：
        # 托管租约心跳新鲜的 active 只记录，避免误杀还在续租的实验。
        with Registry(args.registry) as reg:
            lease = next((x for x in reg.data["leases"] if x["id"] == lease_id), None)
            if lease is None or lease.get("released_at"):
                print("   [skip] 租约已在探测期间被释放")
                continue
            cur_health = lease_health(lease, _now())
            reap_ok = (not args.no_reap) and lease_reapable(lease, cur_health)
            outcome, idle_min = _settle_probe(reg, lease, probe, args.grace_minutes,
                                              allow_reap=reap_ok)
        print(f"   探测：{_probe_note(probe)}")
        if outcome == "busy":
            print("   结论：RUNNING —— 远端仍在跑（GPU 计算 / 产物写入 / 活动 python），租约保留，勿接管。")
        elif outcome == "unreachable":
            print("   结论：UNREACHABLE —— 不自动回收；确认已关机可人工 release。")
        elif outcome == "idle_pending":
            wait = max(args.grace_minutes - (idle_min or 0.0), 0.0)
            stale_note = ("（stale_python：只剩无活动遗留 python 进程）"
                          if probe.get("verdict") == "stale_python" else "")
            if reap_ok:
                print(f"   结论：IDLE —— 首次观测{stale_note}，"
                      f"{wait:.0f} 分钟后再次 verify / acquire 将自动回收。")
            else:
                print(f"   结论：IDLE —— 但托管租约心跳仍新鲜（{cur_health}），只记录不回收；"
                      f"待 owner_lost / abandoned 后才按规则自动回收。")
        else:
            print(f"   结论：REAPED —— 远端 idle ≥{args.grace_minutes:g}min，"
                  f"已自动释放（released_reason=reaped_idle）。")


def _install_signal_handlers():
    def _term(signum, _frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _term)
        except (ValueError, OSError):
            pass


def cmd_run(args):
    """acquire + 周期心跳 + 子进程退出后按远端实况结算。

    与 cmd_acquire 的区别：主流程不长期持有 registry 文件锁（否则 list 会被阻塞），
    心跳线程与结算各自短锁写入。
    """
    lease = _acquire_impl(None, args, mode="run")
    lease_id = lease["id"]
    print(f"已占用 {lease['host']}：{lease_id} experiment={lease['experiment']} "
          f"ETA={lease['expected_done_at']} TTL={lease['expires_at']}")
    print(f"包装命令：{' '.join(args.command)}")

    stop = threading.Event()

    def _beat():
        while not stop.wait(args.heartbeat_interval):
            try:
                with Registry(args.registry) as r:
                    for x in r.data["leases"]:
                        if x["id"] == lease_id and not x.get("released_at"):
                            now = _now()
                            x["heartbeat_at"] = _iso(now)
                            x["renew_count"] = int(x.get("renew_count") or 0) + 1
                            _slide_ttl(x, now)  # 活着就持续阻塞，别让 TTL 先到期变 abandoned
                            r.save()
                            break
            except Exception as exc:  # 心跳失败不拖垮实验
                print(f"[lease] 心跳写入失败：{exc}", file=sys.stderr)

    thread = threading.Thread(target=_beat, name="lease-heartbeat", daemon=True)
    thread.start()
    _install_signal_handlers()
    reason = "normal"
    rc = 0
    try:
        rc = subprocess.run(args.command).returncode
        reason = "normal" if rc == 0 else f"failed:{rc}"
    except KeyboardInterrupt:
        rc = 130
        reason = "signal:interrupt"
    finally:
        stop.set()
        exit_target = None
        with Registry(args.registry) as reg:
            target = next((x for x in reg.data["leases"] if x["id"] == lease_id), None)
            if target and not target.get("released_at"):
                target["owner_exited_at"] = _iso(_now())
                target["owner_exit_reason"] = reason
                reg.save()
                exit_target = {"host": target["host"], "log": target.get("log") or "",
                               "prev_probe": target.get("probe")}
        if exit_target is not None:
            profiles = parse_profiles(args.env)
            profile = profiles.get(exit_target["host"])
            probe = (_probe_remote(profile, exit_target["log"],
                                   min(args.probe_timeout, 15),
                                   prev_probe=exit_target["prev_probe"])
                     if profile else {"verdict": "unreachable", "detail": "缺少主机档案"})
            note = _probe_note(probe)
            with Registry(args.registry) as reg:
                target = next((x for x in reg.data["leases"] if x["id"] == lease_id), None)
                if target and not target.get("released_at"):
                    if _probe_is_idle(probe):
                        _release(target, _now(), "exited_idle", note)
                        reg.save()
                        print(f"已释放 {lease_id}：命令退出（{reason}）且远端 idle（{note}）")
                    else:
                        target["probe"] = probe
                        target["probe_at"] = probe.get("at")
                        reg.save()
                        print(f"未释放 {lease_id}：命令退出（{reason}）但远端 {_probe_note(probe)}；\n"
                              f"  租约保留由 verify / acquire 结算，心跳已停止。"
                              f"确认结束后 `release --id {lease_id}`。")
    return rc


# ---------------------------------------------------------------- 预约释放
def cmd_reserve_release(reg, args):
    hosts = parse_hosts(args.env)
    host = args.host.lower()
    if not hosts:
        sys.exit(f"未在 {args.env} 找到任何实例档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    if host not in hosts:
        sys.exit(f"未知主机档案 '{args.host}'；可选：{', '.join(hosts)}")
    me = args.by or _session_id()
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


def cmd_drain_check(_reg, args):
    host, prof = _profile_or_exit(args.env, args.host)
    t = _now()
    if _reg is not None:
        res = _reservation(_reg, host)
        active = [dict(x) for x in _reg.data["leases"]
                  if x["host"] == host and lease_state(x, t) == ACTIVE]
    else:
        with Registry(getattr(args, "registry", DEFAULT_REGISTRY)) as reg:
            res = _reservation(reg, host)
            active = [dict(x) for x in reg.data["leases"]
                      if x["host"] == host and lease_state(x, t) == ACTIVE]
    print(f"== {host} 租约状态")
    if res:
        print(_reservation_banner(host, res))
    else:
        print("   未预约释放（如需关机请先 reserve-release）")
    for lease in active:
        print(f"   active {lease['id']} experiment={lease.get('experiment')} "
              f"run={lease.get('run') or '-'} started={lease.get('started_at')} "
              f"eta={lease.get('expected_done_at') or '-'} "
              f"hb={_age_str(_heartbeat_age(lease, t))}")
    if not active:
        print("   无 active 租约")

    print(f"\n== {host} 远端探测")
    try:
        proc = subprocess.run(_ssh_prefix(prof) + [_probe_cmd("")],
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
    info = _parse_probe_output(out)
    info["at"] = _iso(_now())
    probe = _classify_probe(info)
    print()
    if _probe_is_busy(probe):
        print(f"结论：BUSY —— {_probe_note(probe)}；"
              f"现在关机/释放会打断在跑实验。等其自然结束再复查。")
        sys.exit(4)
    print(f"结论：IDLE —— {_probe_note(probe)}。")
    if probe.get("verdict") == "stale_python":
        print("提示：只剩无 CPU/产物活动的遗留 python 进程（stale_python）；确认后可清理。")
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


def cmd_drain_archive(_reg, args):
    host, prof = _profile_or_exit(args.env, args.host)
    t = _now()
    if _reg is not None:
        active = [dict(x) for x in _reg.data["leases"]
                  if x["host"] == host and lease_state(x, t) == ACTIVE]
    else:
        with Registry(getattr(args, "registry", DEFAULT_REGISTRY)) as reg:
            active = [dict(x) for x in reg.data["leases"]
                      if x["host"] == host and lease_state(x, t) == ACTIVE]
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


def _add_acquire_args(parser):
    """acquire / run 共用的占机参数。"""
    parser.add_argument("--host", required=True,
                        help="主机档案名（见 jepa_autodl_profiles / .env.autodl）；`any` = 自动挑第一台空闲机")
    parser.add_argument("--experiment", required=True, help="实验 slug（与 experiments/ 目录或报告编号一致）")
    parser.add_argument("--run", default="", help="具体 run 名（远程日志 / checkpoint 名）")
    parser.add_argument("--log", default="", help="远程日志目录，便于定位证据")
    parser.add_argument("--note", default="", help="补充说明（如唯一变量、manifest）")
    parser.add_argument("--eta-hours", type=float, default=None,
                        help="预估完成时间（小时，从现在计）；省略时按主机最近租约中位时长给建议默认；TTL 默认 = ETA + 1h")
    parser.add_argument("--ttl-hours", type=float, default=None,
                        help="租约有效期；默认 ETA + 1h，且不得短于 ETA")
    parser.add_argument("--parallel", action="store_true",
                        help="允许同一 experiment 在其他主机上并行（默认拒绝，避免双开烧卡）")
    parser.add_argument("--allow-queue-bypass", action="store_true",
                        help="队列存在等待任务时仍允许 acquire --host any 直接占机（默认拒绝，避免插队）")
    parser.add_argument("--grace-minutes", type=float, default=DEFAULT_REAP_GRACE_MINUTES,
                        help=f"两次 idle 观测的最小间隔（默认 {DEFAULT_REAP_GRACE_MINUTES:g}min），达标自动回收")
    parser.add_argument("--probe-timeout", type=int, default=DEFAULT_PROBE_TIMEOUT,
                        help=f"远端探测超时秒数（默认 {DEFAULT_PROBE_TIMEOUT}）")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=str(DEFAULT_REGISTRY),
                   help="租约表路径（默认 .trae/autodl/registry.json）")
    p.add_argument("--env", default=str(DEFAULT_ENV), help="实例档案文件（默认 .env.autodl）")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="列主机占用情况（离线，不联网）")
    pl.add_argument("--all", action="store_true", help="包含已释放历史")
    pl.add_argument("--json", action="store_true", help="机器可读输出")
    pl.set_defaults(func=cmd_list)

    pa = sub.add_parser("acquire", help="占用一台主机并登记实验（必须给 ETA）")
    _add_acquire_args(pa)
    pa.set_defaults(func=cmd_acquire)

    pr = sub.add_parser("release", help="实验结束释放主机")
    pr.add_argument("--id", default="", help="租约 id，如 L0003")
    pr.add_argument("--experiment", default="", help="按实验 slug 释放（须唯一匹配未释放租约）")
    pr.add_argument("--reason", default="", help="释放原因（默认 manual）")
    pr.set_defaults(func=cmd_release)

    pn = sub.add_parser("renew", help="续心跳，可选顺延 ETA")
    pn.add_argument("--id", default="", help="租约 id")
    pn.add_argument("--experiment", default="", help="按实验 slug 续租")
    pn.add_argument("--eta-hours", type=float, default=None, help="顺延后的预估完成时间（小时，从现在计）")
    pn.add_argument("--note", default="", help="更新备注")
    pn.set_defaults(func=cmd_renew)

    ps = sub.add_parser("status", help="查看单条租约详情")
    ps.add_argument("--id", default="", help="租约 id")
    ps.add_argument("--experiment", default="", help="按实验 slug 查询")
    ps.set_defaults(func=cmd_status)

    pm = sub.add_parser("amend", help="改 run / log / note / ETA，不换租约 id")
    pm.add_argument("--id", default="", help="租约 id")
    pm.add_argument("--experiment", default="", help="按实验 slug 定位租约")
    pm.add_argument("--run", default="", help="新的 run 名")
    pm.add_argument("--log", default="", help="新的远程日志目录")
    pm.add_argument("--note", default="", help="新的备注")
    pm.add_argument("--eta-hours", type=float, default=None, help="顺延后的预估完成时间（小时，从现在计）")
    pm.set_defaults(func=cmd_amend)

    pt = sub.add_parser("stats", help="按主机汇总租约使用情况（离线）")
    pt.add_argument("--json", action="store_true", help="机器可读输出")
    pt.add_argument("--days", type=float, default=0, help="只统计最近 N 天（默认 0 = 全部）")
    pt.set_defaults(func=cmd_stats)

    pp = sub.add_parser("prune", help="清理很旧的已释放记录（默认 dry-run 式报告）")
    pp.add_argument("--keep-days", type=float, required=True, help="保留最近 N 天的记录")
    pp.add_argument("--dry-run", action="store_true", help="只报告将删除多少条，不写入")
    pp.set_defaults(func=cmd_prune)

    pv = sub.add_parser("verify", help="探测远端进程，核验租约并按规则自动回收")
    pv.add_argument("--id", default="", help="租约 id")
    pv.add_argument("--experiment", default="", help="按实验 slug 核验")
    pv.add_argument("--host", default="", help="核验该主机所有未释放租约")
    pv.add_argument("--all", action="store_true", help="核验全部未释放租约")
    pv.add_argument("--grace-minutes", type=float, default=DEFAULT_REAP_GRACE_MINUTES,
                    help=f"两次 idle 观测的最小间隔（默认 {DEFAULT_REAP_GRACE_MINUTES:g}min）")
    pv.add_argument("--timeout", type=int, default=DEFAULT_PROBE_TIMEOUT,
                    help=f"ssh 探测超时秒数（默认 {DEFAULT_PROBE_TIMEOUT}）")
    pv.add_argument("--no-reap", action="store_true", help="只观测记录，不自动回收")
    pv.set_defaults(func=cmd_verify)

    prun = sub.add_parser("run", help="占机 + 周期心跳 + 包装命令退出后按远端实况结算")
    _add_acquire_args(prun)
    prun.add_argument("--heartbeat-interval", type=int, default=DEFAULT_HEARTBEAT_INTERVAL,
                      help=f"心跳间隔秒数（默认 {DEFAULT_HEARTBEAT_INTERVAL}）")
    prun.add_argument("command", nargs=argparse.REMAINDER,
                      help="-- 之后的包装命令，如 python dev/monitor_remote.py 300 <run>")
    prun.set_defaults(func=None)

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


_SELF_LOCKED = {"run", "acquire", "verify", "drain-check", "drain-archive"}


def main():
    args = build_parser().parse_args()
    if args.cmd == "run":
        if args.command and args.command[0] == "--":
            args.command = args.command[1:]
        if not args.command:
            sys.exit("run 需要在 `--` 之后提供包装命令")
        sys.exit(cmd_run(args))
    if args.cmd in _SELF_LOCKED:
        args.func(None, args)
        return
    with Registry(args.registry) as reg:
        args.func(reg, args)


if __name__ == "__main__":
    main()
