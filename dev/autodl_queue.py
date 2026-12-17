#!/usr/bin/env python3
"""AutoDL 远程主机集中排队与自动分配（复用 autodl_lease 的租约表）。

解决多 Agent 并行时「各自 acquire / 轮询 / 抢机」造成的混乱：所有实验统一提交到一个
FIFO 队列，由单实例本地守护进程按顺序把空闲主机租给队首；守护进程同时集中负责可疑
租约的远端探测与回收，避免每个 Agent 重复探测和反复重试。主机档案仍只在 `.env.autodl`
维护（私密连接信息不落盘到别处），主机元数据（标签 / 备注 / 启停）与队列状态统一登记在
同一份 `.trae/autodl/registry.json`，用 `board` 查看统一状态视图。

用法：
    # —— 主机统一注册与状态视图 ——
    python dev/autodl_queue.py host list
    python dev/autodl_queue.py host register --host <profile> --tags 4090,fast --note "主力卡"
    python dev/autodl_queue.py host register --host <profile> --skip-prepare --note "仅改备注"
    python dev/autodl_queue.py host register --host <profile> --disable
    python dev/autodl_queue.py board [--json]

    # —— 提交、排队与领取租约 ——
    python dev/autodl_queue.py queue submit --experiment c601-queue-smoke --run jepa_0.3b_c601 --log /root/tf-logs/jepa --eta-hours 1.5
    python dev/autodl_queue.py queue wait --id Q0001 [--json]
    python dev/autodl_queue.py queue submit ... --wait          # 提交并阻塞到拿到主机
    python dev/autodl_queue.py queue submit ... --host westb4090 --tag fast
    python dev/autodl_queue.py queue list [--all] [--json]
    python dev/autodl_queue.py queue cancel --id Q0001 [--force]

    # —— 守护进程（submit/wait 默认自动拉起）——
    python dev/autodl_queue.py queue start
    python dev/autodl_queue.py queue stop
    python dev/autodl_queue.py queue serve     # 前台调试

    # —— 远程环境准备（主机空闲，或传入自己持有的 --lease-id）——
    python dev/autodl_queue.py host prepare --host <profile> [--lease-id Lxxxx] [--dry-run]
    python dev/autodl_queue.py host prepare --host <profile> --no-sync --cuda-extra cu126

    # —— 退租前准备（预约 → 空闲检查 → 归档 → 关机后收尾）——
    python dev/autodl_queue.py host retire --host <profile> --reason "实例退役" [--dest <本地目录>]
    python dev/autodl_queue.py host retire-done --host <profile>

约定：
- 一台主机同一时间仍只分配一条租约；队列严格 FIFO（按提交时间，再按 job id）。
- 预分配条件：主机在 .env.autodl 存在、未被 `--disable`、未处于 `reserve-release`、
  且没有任何未释放租约（可疑租约由守护进程按 `verify` 同规则先在远端核验 / 回收）。
- `queue wait` 拿到的是标准租约（lease id 记为 `Lxxxx`，`queue_job` 字段关联 job）；
  实验结束仍用 `python dev/autodl_lease.py release --id Lxxxx` 释放，队列会自动把
  job 结算为 `done`。等待超时、Ctrl-C 或 `queue cancel` 会取消尚未分配的排队。
- 队列与守护进程只在本机文件锁内读写同一份 registry.json，不引入额外服务或端口。
- `host register`：默认先执行与 `host prepare` 相同的远端环境准备，成功后才写入 / 启用
  主机登记元数据（准备失败则不写入新主机、不改变原状态）；只想改 tags/note/启停时用
  `--skip-prepare`（`--disable` 也自动跳过准备）；`--dry-run` 只打印登记与准备计划。
- `host prepare`：检查主机未被预约且无他人未释放租约（自己的租约用 `--lease-id`）；
  空闲主机会先临时占一条 `__host_prepare__` 租约（结束含失败自动释放），避免准备期间
  被其他 Agent / 队列抢占。随后 ssh 探测 GPU / 磁盘 / 数据目录 → rsync 源码（排除
  data/experiments 等大目录）→ 建公共目录 → 远端 `uv sync`（自动选 CUDA extra）→
  验证 torch CUDA / 依赖。训练数据默认 `--data-mode sync`：盘点本机与其他实例上的
  Flickr/COCO parquet，缺失时优先 **实例直传**（SSH agent 转发 + rsync），失败再经本机
  SSH 流中转（不落本机磁盘）；已有 parquet 会软链到标准数据目录并抽查图片字节/引用。
  `audit` 只盘点不复制；注册流程不自动公网下载。`--data-path <远端绝对路径>` 用于
  补传图片目录等任意文件，保持原路径；
  `--data-from` 限定源主机，`--data-max-gb` / `--data-timeout` 控制上限。超大数据
  （ImageNet/COCO 原图整盘）优先公共挂载或 AutoDL 控制台「跨实例拷贝数据盘」。
  数据结果与警告写入 `last_prepare.data`；`usable` 只表示训练必需 parquet 与首个样本
  图片检查通过，不代表已生成混合 manifest、独立 eval split 或全量图片完整。默认只警告，
  `--require-data` 才让准备失败。`--dry-run` 只打印计划。
- `host retire`：登记 `reserve-release`（队列 / acquire 即刻停止分配）、取消固定在该主机
  的排队 job → 有未释放租约默认拒绝（`--allow-active` 可继续）→ 复用 lease 工具做
  `drain-check`（BUSY/UNREACHABLE 退出码原样返回并保留预约）→ 空闲后归档 `/root/tf-logs`、
  `/root/autodl-tmp/jepa_*` run 与 `/root/JEPA` 源码快照并写 manifest + 远端 sha256 到
  `--dest`（默认 `experiments/<date>_retire-<host>/raw`；`--skip-archive` 可跳过）。
  关机 / 释放实例后执行 `host retire-done`：注销预约并默认把主机元数据 `enabled=false`
  （`--keep-enabled` 保留），避免 profile 未清理时队列再次分配到已销毁实例。
- `--registry` / `--env` 可指向测试文件，便于在临时目录验证而不污染真实租约表。
"""

import argparse
import datetime as dt
import fcntl
import json
import os
import queue as _queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev import autodl_lease as lease  # noqa: E402
from dev.common import autodl_data as dataops  # noqa: E402

DEFAULT_INTERVAL = 2.0
DEFAULT_PROBE_INTERVAL = 60.0
DEFAULT_PROBE_WORKERS = 4
DEFAULT_PROBE_BACKOFF_MAX = 600.0
DEFAULT_PRUNE_KEEP_DAYS = 14.0
DEFAULT_PRUNE_INTERVAL_HOURS = 24.0
DEFAULT_LOG_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_WAIT_TIMEOUT_HOURS = 12.0
DEFAULT_POLL_SECONDS = 0.5
DAEMON_STOP_GRACE_SECONDS = 5.0

QUEUED, ASSIGNED, DONE, CANCELED, EXPIRED = (
    "queued", "assigned", "done", "canceled", "expired")
TERMINAL = (DONE, CANCELED, EXPIRED)
JOB_STATES = (QUEUED, ASSIGNED, DONE, CANCELED, EXPIRED)

# ---------------------------------------------------------------- 通用小工具
def _now():
    return lease._now()


def _iso(t):
    return lease._iso(t)


def _ts(s):
    return lease._parse_ts(s)


def _die(code, msg):
    print(msg, file=sys.stderr)
    sys.exit(code)


def _norm_tags(raw):
    """接受逗号 / 空格分隔字符串或列表，去重并保序。"""
    if raw is None:
        return []
    items = raw if isinstance(raw, (list, tuple)) else str(raw).replace(",", " ").split()
    out = []
    for item in items:
        tag = str(item).strip()
        if tag and tag not in out:
            out.append(tag)
    return out


def _ensure_queue(reg):
    q = reg.data.setdefault("queue", {})
    q.setdefault("next_id", 1)
    q.setdefault("jobs", [])
    q.setdefault("last_tick_at", None)
    q.setdefault("last_prune_at", None)
    reg.data.setdefault("hosts", {})
    return q


def _data_brief(meta):
    data = ((meta.get("last_prepare") or {}).get("data") or {})
    states = []
    for name, entry in (data.get("datasets") or {}).items():
        if entry.get("usable"):
            state = "ok"
        elif entry.get("ready"):
            state = "image?"
        else:
            state = "missing"
        states.append(f"{name}:{state}")
    if not states:
        return ""
    return " data=" + ",".join(states)


def _host_meta(reg, name):
    raw = (reg.data.get("hosts") or {}).get(name) or {}
    return {
        "tags": _norm_tags(raw.get("tags") or []),
        "note": raw.get("note") or "",
        "enabled": bool(raw.get("enabled", True)),
        "last_prepare": raw.get("last_prepare") or None,
    }


def _jobs(reg):
    return _ensure_queue(reg)["jobs"]


def _find_job(jobs, job_id):
    for job in jobs:
        if job["id"].upper() == str(job_id).upper():
            return job
    return None


def _queued_order(reg):
    return sorted([j for j in _jobs(reg) if j["state"] == QUEUED],
                  key=lambda j: (j.get("submitted_at") or "", j["id"]))


def _job_position(reg, job_id):
    for idx, job in enumerate(_queued_order(reg), 1):
        if job["id"] == job_id:
            return idx
    return None


def _live_lease_for(reg, experiment, t, ignore_lease_id=""):
    for x in reg.data["leases"]:
        if x["id"] == ignore_lease_id:
            continue
        if x.get("released_at"):
            continue
        if x.get("experiment") == experiment and lease.lease_state(x, t) != lease.RELEASED:
            return x
    return None


def _active_job_for(reg, experiment, ignore_job_id=""):
    for job in _jobs(reg):
        if job["id"] == ignore_job_id:
            continue
        if job.get("experiment") == experiment and job["state"] in (QUEUED, ASSIGNED):
            return job
    return None


def _select_job(reg, args):
    """按 --id 或 --experiment 定位 job；--experiment 取唯一未终结 job。"""
    jobs = _jobs(reg)
    job_id = getattr(args, "id", "") or ""
    experiment = getattr(args, "experiment", "") or ""
    if job_id:
        job = _find_job(jobs, job_id)
        if not job:
            _die(2, f"没有队列任务 {job_id}")
        return job
    if not experiment:
        _die(2, "请用 --id 或 --experiment 指定队列任务")
    hits = [j for j in jobs if j.get("experiment") == experiment and j["state"] in (QUEUED, ASSIGNED)]
    if not hits:
        _die(2, f"没有未终结的队列任务 experiment={experiment}")
    if len(hits) > 1:
        _die(2, f"experiment={experiment} 对应多个队列任务（{', '.join(j['id'] for j in hits)}），"
                f"请用 --id 指定")
    return hits[0]


# ---------------------------------------------------------------- 主机统一注册
def cmd_host_list(reg, args):
    hosts = lease.parse_hosts(args.env)
    rows = []
    for name in hosts:
        meta = _host_meta(reg, name)
        rows.append({"host": name, **meta})
    extra = sorted(set((reg.data.get("hosts") or {})) - set(hosts))
    for name in extra:
        meta = _host_meta(reg, name)
        rows.append({"host": name, **meta, "missing_in_env": True})
    if args.json:
        print(json.dumps({"env": str(args.env), "hosts": rows}, ensure_ascii=False, indent=2))
        return
    print(f"主机档案（{args.env}）与登记元数据（{reg.path}）\n")
    print(f"{'host':<14} {'enabled':<8} {'tags':<24} note")
    for row in rows:
        mark = "  ⚠ 不在 .env.autodl" if row.get("missing_in_env") else ""
        print(f"{row['host']:<14} {'yes' if row['enabled'] else 'no':<8} "
              f"{','.join(row['tags']) or '-':<24} {row['note'] or '-'}{mark}")
    if not rows:
        print("（未找到任何主机档案，请先配置 .env.autodl）")


def cmd_host_register(_reg, args):
    """登记主机元数据；默认同时执行远端环境准备，准备失败则不写入 / 不启用。"""
    hosts = lease.parse_hosts(args.env)
    host = args.host.lower()
    if host not in hosts:
        _die(2, f"未知主机档案 '{args.host}'；可选：{', '.join(hosts) or '（.env.autodl 为空）'}\n"
                f"  .env.autodl 仍是主机连接配置的唯一来源，请先在那里添加 AUTODL_{host.upper()}_HOST 等字段。")
    if args.enable and args.disable:
        _die(2, "--enable 与 --disable 不能同时使用")
    profiles = lease.parse_profiles(args.env)
    prof = profiles.get(host)
    if not prof:
        _die(2, f"主机 {host} 在 .env.autodl 中缺少完整连接档案（HOST/PORT/USER/KEY）。")
    prepare_needed = (not args.skip_prepare) and (not args.disable)

    if args.dry_run:
        action = "prepare+register" if prepare_needed else (
            "register-only（--skip-prepare）" if args.skip_prepare else "register-only（--disable）")
        print(f"[dry-run] host register {host}: {action} tags={args.tags or '-'} "
              f"note={args.note or '-'}（不写登记表）")
        if prepare_needed:
            _prepare_host(args, host, prof)
        return 0

    if prepare_needed:
        print(f"[register] 先执行远端环境准备 host={host}（失败则不写入登记）...")
        _prepare_host(args, host, prof)

    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        hosts_meta = reg.data["hosts"]
        old = hosts_meta.get(host) or {}
        now = _iso(_now())
        tags = _norm_tags(args.tags) if args.tags is not None else _norm_tags(old.get("tags") or [])
        note = args.note if args.note is not None else (old.get("note") or "")
        if args.enable:
            enabled = True
        elif args.disable:
            enabled = False
        else:
            enabled = bool(old.get("enabled", True))
        entry = dict(old)
        entry.update({
            "tags": tags,
            "note": note,
            "enabled": enabled,
            "registered_at": old.get("registered_at") or now,
            "updated_at": now,
        })
        hosts_meta[host] = entry
        reg.save()
        last_prepare = entry.get("last_prepare")
    print(f"已登记主机 {host}：enabled={'yes' if enabled else 'no'} tags={','.join(tags) or '-'} "
          f"note={note or '-'} prepare={'yes' if prepare_needed else 'skipped'}")
    if args.skip_prepare and not last_prepare:
        print(f"⚠ 未执行远端环境准备（--skip-prepare）；该主机尚无 last_prepare，"
              f"队列分配前建议先 `host prepare --host {host}`。")
    return 0


# ---------------------------------------------------------------- 远程环境准备
def _env_setting(env_path, name, default=""):
    """读取 .env.autodl 中非私密的公共设置（REMOTE_REPO / TB_LOGS_DIR 等）。"""
    try:
        lines = Path(env_path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return default
    pat = re.compile(r"^\s*(?:export\s+)?" + re.escape(name) + r"=(.*?)\s*$")
    for line in reversed(lines):
        m = pat.match(line)
        if not m:
            continue
        val = m.group(1).strip()
        if len(val) >= 2 and val[0] in "\"'" and val[-1] == val[0]:
            val = val[1:-1]
        if val:
            return val
    return default


def _profile_or_die(args, host_arg):
    host, prof = lease._profile_or_exit(args.env, host_arg.lower())
    return host, prof


def _run_remote_capture(profile, cmd, timeout, what):
    argv = lease._ssh_prefix(profile) + [cmd]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        _die(1, f"[{what}] 远程命令超时（{timeout}s）")
    if proc.returncode != 0:
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        _die(2, f"[{what}] 远端命令失败（rc={proc.returncode}）：\n{out[-2000:]}")
    return proc.stdout or ""


def _run_remote_stream(profile, cmd, timeout, what):
    argv = lease._ssh_prefix(profile) + [cmd]
    try:
        proc = subprocess.run(argv, timeout=timeout)
    except subprocess.TimeoutExpired:
        _die(1, f"[{what}] 远程命令超时（{timeout}s）")
    if proc.returncode != 0:
        _die(2, f"[{what}] 远端命令失败（rc={proc.returncode}）")
    return proc.returncode


def _prepare_probe_cmd(remote_repo, remote_python):
    repo = shlex.quote(remote_repo)
    py = shlex.quote(remote_python)
    return (
        "echo hostname=$(hostname); "
        "if command -v nvidia-smi >/dev/null 2>&1; then "
        "echo gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1); "
        "echo gpu_cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1); "
        "echo gpu_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1); "
        "else echo gpu_name=; echo gpu_cap=; echo gpu_mem=; fi; "
        "echo disk_root=$(df -BG --output=avail / 2>/dev/null | tail -1 | tr -d ' '); "
        "echo disk_data=$(df -BG --output=avail /root/autodl-tmp 2>/dev/null | tail -1 | tr -d ' '); "
        "for d in /root/autodl-pub /root/autodl-nas /root/autodl-fs /root/datasets; do "
        "[ -d \"$d\" ] && echo data_root=$d; done; "
        f"[ -d {repo} ] && echo repo=yes || echo repo=no; "
        f"[ -x {py} ] && echo venv=yes || echo venv=no; "
        "command -v uv >/dev/null 2>&1 && echo uv=yes || echo uv=no; true"
    )


def _parse_prepare_probe(out):
    info = {"data_roots": []}
    for line in out.splitlines():
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key == "data_root":
            if val:
                info["data_roots"].append(val)
        else:
            info[key] = val
    return info


def _prepare_dirs(args, remote_repo):
    settings = {
        "TB_LOGS_DIR": _env_setting(args.env, "TB_LOGS_DIR", "/root/tf-logs"),
        "AUTODL_WORK_ROOT": _env_setting(args.env, "AUTODL_WORK_ROOT",
                                         "/root/autodl-tmp/jepa_autodl"),
        "AUTODL_RUNS_DIR": _env_setting(args.env, "AUTODL_RUNS_DIR",
                                        "/root/autodl-tmp/jepa_autodl/runs"),
        "AUTODL_MANIFEST": _env_setting(args.env, "AUTODL_MANIFEST",
                                        "/root/autodl-tmp/jepa_autodl/data/autodl_manifest.json"),
    }
    dirs = [remote_repo, settings["TB_LOGS_DIR"], settings["AUTODL_WORK_ROOT"],
            settings["AUTODL_RUNS_DIR"], str(Path(settings["AUTODL_MANIFEST"]).parent)]
    out, seen = [], set()
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out, settings


def _prepare_rsync_cmd(profile, remote_repo):
    ssh_argv = lease._ssh_prefix(profile)
    ssh_opts = " ".join(shlex.quote(x) for x in ssh_argv[:-1])
    target = ssh_argv[-1]
    return [
        "rsync", "-az", "--partial", "-e", ssh_opts,
        "--exclude", ".git/", "--exclude", ".venv/", "--exclude", ".trae/",
        "--exclude", "experiments/", "--exclude", "runs/", "--exclude", "logs/",
        "--exclude", "data/", "--exclude", "raw/", "--exclude", "image_final_mean/",
        "--exclude", "lean-math/", "--exclude", "__pycache__/", "--exclude", "*.pyc",
        "--exclude", ".pytest_cache/", "--exclude", ".env.autodl*",
        str(ROOT) + "/", f"{target}:{remote_repo.rstrip('/')}/",
    ]


def _pick_cuda_extra(requested, probe):
    if requested and requested != "auto":
        return requested
    cap = (probe.get("gpu_cap") or "").split(".")[0]
    if not probe.get("gpu_name") or not cap.isdigit():
        return "cpu"
    return "cu130" if int(cap) >= 12 else "cu126"


def _bootstrap_script(remote_repo, remote_python, extra):
    return "\n".join([
        "set -euo pipefail",
        f"cd {shlex.quote(remote_repo)}",
        "if ! command -v uv >/dev/null 2>&1; then",
        "  PY_BOOT=$(command -v python3 || command -v python || true)",
        "  if [ -z \"$PY_BOOT\" ]; then",
        "    for c in /root/miniconda3/bin/python3 /root/miniconda3/bin/python "
        "/opt/conda/bin/python3 /usr/bin/python3 /usr/local/bin/python3; do "
        "if [ -x \"$c\" ]; then PY_BOOT=\"$c\"; break; fi; done",
        "  fi",
        "  [ -n \"$PY_BOOT\" ] || { echo 'uv bootstrap 需要 python3/python，远端未找到' >&2; exit 1; }",
        "  export PATH=\"$(dirname \"$PY_BOOT\"):$HOME/.local/bin:$PATH\"",
        "  \"$PY_BOOT\" -m pip install -U uv -i https://pypi.tuna.tsinghua.edu.cn/simple",
        "fi",
        "command -v uv >/dev/null 2>&1 || { echo 'uv 安装后仍不可用' >&2; exit 1; }",
        "export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple",
        f"uv sync --extra {extra} --extra data --extra hf --extra train",
        f"uv pip install --python {shlex.quote(remote_python)} 'bitsandbytes>=0.43' || true",
        "uv cache clean || true",
    ])


def _verify_env_cmd(remote_python):
    code = (
        "import torch, datasets, transformers, PIL; "
        "print('torch=' + torch.__version__); "
        "print('cuda=' + str(torch.cuda.is_available())); "
        "print('cuda_build=' + str(torch.version.cuda)); "
        "print('gpu=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')); "
        "print('datasets=' + datasets.__version__)"
    )
    return f"{shlex.quote(remote_python)} -c {shlex.quote(code)}"


def _record_prepare(registry_path, host, record):
    with lease.Registry(registry_path) as reg:
        _ensure_queue(reg)
        entry = dict((reg.data["hosts"] or {}).get(host) or {})
        now = _iso(_now())
        entry.setdefault("registered_at", now)
        entry.setdefault("tags", [])
        entry.setdefault("note", "")
        entry.setdefault("enabled", True)
        entry["updated_at"] = now
        old_prepare = entry.get("last_prepare") or {}
        new_data = (record.get("data") or {})
        if new_data.get("mode") == "off" and old_prepare.get("data"):
            # --data-mode off 只表示本次跳过盘点，不应抹掉上一次的数据可用性证据。
            merged = dict(old_prepare["data"])
            if new_data.get("explicit_paths") or new_data.get("transfers"):
                merged["last_explicit_action"] = new_data
            record["data"] = merged
        entry["last_prepare"] = record
        reg.data["hosts"][host] = entry
        reg.save()


def _prepare_host_targets(args):
    remote_repo = args.remote_repo or _env_setting(args.env, "REMOTE_REPO", "/root/JEPA")
    remote_python = args.remote_python or _env_setting(args.env, "REMOTE_PYTHON", "")
    if not remote_python or (args.remote_repo and remote_python == "/root/JEPA/.venv/bin/python"):
        remote_python = remote_repo.rstrip("/") + "/.venv/bin/python"
    dirs, settings = _prepare_dirs(args, remote_repo)
    return remote_repo, remote_python, dirs, settings


def _prepare_host_body(args, host, prof, remote_repo, remote_python, dirs, settings):
    """远端探测 / 同步 / bootstrap / 验证并登记 last_prepare；dry-run 返回 None。"""
    probe_cmd = _prepare_probe_cmd(remote_repo, remote_python)
    rsync_cmd = _prepare_rsync_cmd(profile=prof, remote_repo=remote_repo)
    probe_argv = lease._ssh_prefix(prof) + [probe_cmd]
    if args.dry_run:
        print("[dry-run] host prepare 计划：")
        print("1) 探测：" + shlex.join(probe_argv))
        mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
        print("2) 建公共目录：" + shlex.join(lease._ssh_prefix(prof) + [mkdir_cmd]))
        if args.sync:
            print("3) 同步代码：" + shlex.join(rsync_cmd))
        else:
            print("3) 同步代码：跳过（--no-sync）")
        extra = args.cuda_extra
        if args.bootstrap:
            if extra == "auto":
                extra = "<auto:按 GPU compute_cap 选 cu126/cu130，无 GPU 用 cpu>"
            print("4) uv sync：" + shlex.join(
                lease._ssh_prefix(prof) + [_bootstrap_script(remote_repo, remote_python, extra)]))
        else:
            print("4) uv sync：跳过（--no-bootstrap）")
        print("5) 验证：" + shlex.join(lease._ssh_prefix(prof) + [_verify_env_cmd(remote_python)]))
        print(f"6) 训练数据：mode={args.data_mode} datasets={','.join(args.dataset or dataops.DEFAULT_DATASETS)} "
              f"from={args.data_from or 'any-peer'} data_dir={args.data_dir or settings['AUTODL_WORK_ROOT'] + '/data'}")
        for p in args.data_path or []:
            print(f"   --data-path {p}（已存在文件跳过；目录增量补全；否则从其他实例复制）")
        if args.data_mode == "audit":
            print("   audit 只盘点并报告其他主机候选，不传输；不会自动公网下载")
        elif args.data_mode == "sync":
            print("   sync 缺失 parquet 优先实例直传；已有 parquet 只软链/校验；不会自动公网下载")
        return None

    print(f"[prepare] 主机 {host} 远端探测...")
    probe = _parse_prepare_probe(
        _run_remote_capture(prof, probe_cmd, args.timeout, "prepare-probe"))
    print(f"  hostname={probe.get('hostname') or '-'}  "
          f"GPU={probe.get('gpu_name') or '-'} {probe.get('gpu_mem') or ''}".rstrip())
    print(f"  disk avail: /={probe.get('disk_root') or '-'} "
          f"/root/autodl-tmp={probe.get('disk_data') or '-'}")
    print(f"  data roots: {', '.join(probe['data_roots']) or '（未发现常见数据目录）'}")
    print(f"  repo={probe.get('repo', '?')} venv={probe.get('venv', '?')} "
          f"uv={probe.get('uv', '?')} remote_repo={remote_repo}")
    if not args.sync and probe.get("repo") != "yes":
        _die(2, f"远端仓库 {remote_repo} 不存在且指定了 --no-sync；去掉 --no-sync 先同步代码。")

    mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in dirs)
    _run_remote_capture(prof, mkdir_cmd, args.timeout, "prepare-mkdir")

    synced = False
    if args.sync:
        print(f"[prepare] rsync 代码 -> {host}:{remote_repo}（排除 .venv/.git/experiments/data 等）...")
        proc = subprocess.run(rsync_cmd, timeout=args.sync_timeout)
        if proc.returncode != 0:
            _die(2, f"[prepare-sync] rsync 失败（rc={proc.returncode}）")
        synced = True
        print("[prepare] 代码同步完成。")

    extra = _pick_cuda_extra(args.cuda_extra, probe)
    if args.bootstrap:
        print(f"[prepare] 在远端 uv sync（extra={extra}）...")
        script = _bootstrap_script(remote_repo, remote_python, extra)
        _run_remote_stream(prof, script, args.bootstrap_timeout, "prepare-bootstrap")

    print("[prepare] 验证远端 Python 环境...")
    ver_out = _run_remote_capture(prof, _verify_env_cmd(remote_python),
                                  args.timeout, "prepare-verify")
    info = {}
    for line in ver_out.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            info[k.strip()] = v.strip()
    if probe.get("gpu_name") and info.get("cuda", "").lower() != "true":
        _die(1, f"远端有 GPU（{probe.get('gpu_name')}）但 torch.cuda.is_available()=False；"
                f"当前 extra={extra}，请检查驱动/CUDA extra 是否匹配。")
    if getattr(args, "require_data", False) and args.data_mode == "off":
        _die(2, "--require-data 与 --data-mode off 冲突：未进行数据检查")
    data_record = dataops.prepare_training_data(
        args, host, prof, lease.parse_profiles(args.env), settings, probe,
        remote_python=remote_python, remote_repo=remote_repo)
    if getattr(args, "require_data", False):
        unusable = [name for name, entry in data_record["datasets"].items()
                    if not entry.get("usable")]
        if unusable:
            _die(1, f"--require-data：训练数据尚不可用：{', '.join(unusable)}；"
                    f"请按上面的警告从其他主机同步图片/parquet，或去掉 --require-data。")
    record = {
        "at": _iso(_now()),
        "ok": True,
        "code_rev": lease._git_rev(),
        "remote_repo": remote_repo,
        "remote_python": remote_python,
        "cuda_extra": extra,
        "synced": synced,
        "bootstrapped": bool(args.bootstrap),
        "gpu": probe.get("gpu_name") or "",
        "gpu_mem": probe.get("gpu_mem") or "",
        "disk_root": probe.get("disk_root") or "",
        "disk_data": probe.get("disk_data") or "",
        "data_roots": probe["data_roots"],
        "torch": info.get("torch") or "",
        "cuda": info.get("cuda") or "",
        "cuda_build": info.get("cuda_build") or "",
        "gpu_runtime": info.get("gpu") or "",
        "data": data_record,
    }
    _record_prepare(args.registry, host, record)
    print(f"[prepare] 完成：torch={record['torch']} cuda={record['cuda']} "
          f"build={record['cuda_build']} runtime_gpu={record['gpu_runtime']} "
          f"datasets={info.get('datasets') or '-'}")
    print(f"  已登记到主机元数据 last_prepare；用 `board` 查看统一状态。")
    return record


def _prepare_host(args, host, prof):
    """执行远端环境准备：检查 / 临时占用租约防并发抢占 → 远端准备 → 登记 last_prepare。

    dry-run 返回 None，否则返回 record；临时占用的租约在结束（含失败）时自动释放。
    """
    remote_repo, remote_python, dirs, settings = _prepare_host_targets(args)
    temp_lease_id = None
    # 防止在他人正在使用的主机上改环境；自己已持有的租约需显式 --lease-id
    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        res = lease._reservation(reg, host)
        if res:
            _die(lease.EXIT_RESERVED,
                 f"主机 {host} 已预约释放（reason={res.get('reason') or '-'}），拒绝准备环境。")
        live = [x for x in reg.data["leases"]
                if x["host"] == host and not x.get("released_at")]
        if args.lease_id:
            hit = next((x for x in live if x["id"].upper() == args.lease_id.upper()), None)
            if not hit:
                _die(2, f"租约 {args.lease_id} 不在主机 {host} 的未释放租约中；"
                        f"未释放：{', '.join(x['id'] for x in live) or '无'}")
        elif live and not args.allow_active:
            _die(lease.EXIT_BUSY,
                 f"主机 {host} 有未释放租约 {live[0]['id']}（{live[0].get('experiment')}）；"
                 f"若已由你持有请加 --lease-id {live[0]['id']}，或加 --allow-active。")
        if not live and not args.dry_run:
            budget_h = max(1.0, (args.bootstrap_timeout + args.sync_timeout
                                 + args.data_timeout + 4 * args.timeout) / 3600.0 + 0.5)
            tmp = lease.make_lease(
                reg, host, "__host_prepare__", run="", log="",
                note="host prepare 环境准备临时占用（结束自动释放）",
                eta_hours=budget_h, ttl_hours=budget_h + 1.0,
                mode="manual", t=lease._now())
            reg.save()
            temp_lease_id = tmp["id"]
            print(f"[prepare] 已临时占用 {host} 租约 {temp_lease_id} 防并发抢占，"
                  f"准备结束自动释放。", flush=True)
    outcome = "prepare_failed"
    try:
        record = _prepare_host_body(args, host, prof, remote_repo, remote_python, dirs, settings)
        outcome = "prepare_done"
        return record
    finally:
        if temp_lease_id:
            try:
                with lease.Registry(args.registry) as reg2:
                    target = next((x for x in reg2.data["leases"]
                                   if x["id"] == temp_lease_id), None)
                    if target and not target.get("released_at"):
                        lease._release(target, lease._now(), outcome,
                                       "host prepare 临时租约自动释放")
                        reg2.save()
            except Exception as exc:  # 释放失败不掩盖原异常
                print(f"[prepare] 临时租约 {temp_lease_id} 释放失败：{exc}", file=sys.stderr)


def cmd_host_prepare(_reg, args):
    host, prof = _profile_or_die(args, args.host)
    _prepare_host(args, host, prof)
    return 0


# ---------------------------------------------------------------- 退租前准备
def cmd_host_retire(_reg, args):
    host, prof = _profile_or_die(args, args.host)
    dest = Path(args.dest).expanduser().resolve() if args.dest else (
        ROOT / "experiments"
        / f"{_now().strftime('%Y-%m-%d')}_retire-{host}" / "raw"
    )
    if args.dry_run:
        print("[dry-run] host retire 计划：")
        print(f"1) 登记预约释放 reservation host={host} reason={args.reason}")
        print(f"2) 取消排队中固定到 {host} 的 job（若有）")
        print(f"3) drain-check --host {host}（远端进程 / GPU 探测）")
        if args.skip_archive:
            print("4) 跳过归档（--skip-archive）")
        else:
            print(f"4) 若空闲且租约已释放：归档到 {dest}（logs / runs / repo + manifest + sha256）")
        print(f"5) 关机/释放实例后：python dev/autodl_queue.py host retire-done --host {host}")
        return 0
    me = args.by or lease._session_id()
    t = _now()
    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        reservations = reg.data.setdefault("reservations", {})
        old = reservations.get(host)
        if old and not args.force and old.get("by") not in (None, "", me):
            _die(1, f"主机 {host} 已有预约（by={old.get('by')} reason={old.get('reason')}），"
                    f"不得覆盖他人预约；确需覆盖用 --force。")
        reservations[host] = {
            "state": lease.RESERVED,
            "reason": args.reason,
            "by": me,
            "created_at": old.get("created_at") if old and old.get("by") == me else lease._iso(t),
            "deadline": args.deadline or "",
            "migrate_to": args.migrate_to or ("" if args.skip_archive else str(dest)),
            "note": args.note or "",
            "retire": {"started_at": lease._iso(t), "archive_dest": "" if args.skip_archive else str(dest)},
        }
        canceled = []
        for job in _jobs(reg):
            if job["state"] == QUEUED and (job.get("host") or "any") == host:
                job["state"] = CANCELED
                job["finished_at"] = lease._iso(t)
                job["finish_reason"] = "host_retire"
                canceled.append(job["id"])
        unreleased = [dict(x, health=lease.lease_health(x, t)) for x in reg.data["leases"]
                      if x["host"] == host and not x.get("released_at")]
        reg.save()
    print(f"已登记预约释放：{host} reason={args.reason} by={me}（此后队列 / acquire 不再分配该主机）")
    if canceled:
        print(f"已取消排队中固定到 {host} 的任务：{', '.join(canceled)}")
    if unreleased and not args.allow_active:
        lines = [f"  {x['id']} {x.get('experiment') or '-'} {x['health']}" for x in unreleased]
        print("存在未释放租约，先结束并释放后再重跑 host retire：\n" + "\n".join(lines))
        print("（确需带未释放租约继续退租用 --allow-active）")
        return 5

    print(f"\n[retire] 1/2 空闲检查 drain-check --host {host}")
    ns_check = argparse.Namespace(env=args.env, host=host, timeout=args.timeout,
                                  registry=args.registry)
    try:
        lease.cmd_drain_check(None, ns_check)
        check_rc = 0
    except SystemExit as exc:
        code = exc.code
        check_rc = code if isinstance(code, int) and code != 0 else (0 if code is None else 1)
    if check_rc != 0:
        print(f"\n[retire] 停止：drain-check 返回 {check_rc}（busy 请等实验结束重跑；"
              f"unreachable 请确认是否已关机，关机后执行 host retire-done --host {host}）。")
        return check_rc

    if args.skip_archive:
        print(f"\n[retire] 已跳过归档（--skip-archive）。下一步：关机/释放实例后执行 "
              f"`python dev/autodl_queue.py host retire-done --host {host}`。")
        return 0

    print(f"\n[retire] 2/2 归档产物 -> {dest}")
    ns_archive = argparse.Namespace(
        env=args.env, host=host, dest=str(dest), run_glob=args.run_glob,
        logs=True, runs=True, repo=True, allow_active=args.allow_active,
        dry_run=False, timeout=args.timeout, registry=args.registry)
    try:
        lease.cmd_drain_archive(None, ns_archive)
        archive_rc = 0
    except SystemExit as exc:
        code = exc.code
        archive_rc = code if isinstance(code, int) and code != 0 else (0 if code is None else 1)
    if archive_rc != 0:
        print(f"\n[retire] 归档失败/中止（rc={archive_rc}）；预约保留，可修复后重跑 host retire。")
        return archive_rc
    with lease.Registry(args.registry) as reg:
        res = (reg.data.get("reservations") or {}).get(host)
        if res is not None:
            info = dict(res.get("retire") or {})
            info.update({"idle_checked_at": lease._iso(t), "archived_at": lease._iso(_now()),
                         "archive_dest": str(dest)})
            res["retire"] = info
            reg.save()
    print(f"\n[retire] 退租前准备完成：{host}\n"
          f"  归档：{dest}\n"
          f"  下一步：关机/释放实例后执行 "
          f"`python dev/autodl_queue.py host retire-done --host {host}`"
          f"（会注销预约并停用该主机元数据；实例仍保留时把 profile 从 .env.autodl 更新/移除）。")
    return 0


def cmd_host_retire_done(_reg, args):
    host = args.host.lower()
    me = args.by or lease._session_id()
    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        reservations = reg.data.setdefault("reservations", {})
        res = reservations.get(host)
        if not res:
            _die(2, f"主机 {host} 没有预约释放记录；若已取消无需重复。")
        owner = res.get("by")
        if owner and me and owner != me and not args.force:
            _die(1, f"预约由 {owner} 建立，当前会话 {me} 不得取消；确需取消用 --force。")
        reservations.pop(host)
        entry = dict((reg.data["hosts"] or {}).get(host) or {})
        now = _iso(_now())
        if not args.keep_enabled:
            entry["enabled"] = False
        entry["updated_at"] = now
        entry["retired_at"] = now
        entry.setdefault("tags", [])
        entry.setdefault("note", "")
        entry.setdefault("registered_at", now)
        reg.data["hosts"][host] = entry
        reg.save()
    state = "仍启用（--keep-enabled）" if args.keep_enabled else "已停用（队列不会再分配）"
    print(f"已注销 {host} 的预约释放；主机元数据{state}。")
    print("若实例已销毁，可从 .env.autodl 删除/注释对应 AUTODL_* 与 jepa_use_autodl case"
          "（需要回滚时先在 .trae/ 留存私密备份）；仍可能复用时保留档案。")
    print("若仍要复用该实例，先确认连接档案可用并执行 `host prepare`，再 `host register --enable`。")


# ---------------------------------------------------------------- 队列提交 / 查看
def _print_job_assignment(job, lease_obj, use_json=False):
    if use_json:
        print(json.dumps({"job": job, "lease": lease_obj}, ensure_ascii=False, indent=2))
        return
    print(f"已分配主机 {job['assigned_host']}：{job['lease_id']}  queue={job['id']} "
          f"experiment={job['experiment']} run={job.get('run') or '-'} "
          f"code={lease_obj.get('code_rev') or '-'}")
    print(f"  ETA={lease_obj['expected_done_at']}（{lease_obj['eta_hours']:g}h） "
          f"TTL={lease_obj['expires_at']}（{lease_obj['ttl_hours']:g}h） mode={lease_obj['mode']}")
    print(f"  结束（含失败/中止）请执行：python dev/autodl_lease.py release --id {lease_obj['id']}")


def cmd_queue_submit(_reg, args):
    hosts = lease.parse_hosts(args.env)
    if not hosts:
        _die(2, f"未在 {args.env} 找到任何主机档案（AUTODL_<PROFILE>_HOST），请先配置 .env.autodl")
    host_scope = (args.host or "any").strip().lower()
    if host_scope != "any" and host_scope not in hosts:
        _die(2, f"未知主机档案 '{args.host}'；可选：any, {', '.join(hosts)}")
    if args.max_wait_hours <= 0:
        _die(2, "--max-wait-hours 必须为正数")
    tags = _norm_tags(args.tag or [])
    with lease.Registry(args.registry) as reg:
        q = _ensure_queue(reg)
        t = _now()
        advice_hosts = [host_scope] if host_scope != "any" else list(hosts)
        if tags and host_scope == "any":
            matched = [h for h in hosts
                       if set(tags).issubset(set(_host_meta(reg, h)["tags"]))]
            if matched:
                advice_hosts = matched
        eta_hours = lease._resolve_eta_hours(
            reg, advice_hosts, t, args.eta_hours, label="候选主机")
        ttl = args.ttl_hours if args.ttl_hours is not None else eta_hours + lease.DEFAULT_ETA_SLACK_HOURS
        if ttl < eta_hours:
            _die(2, f"--ttl-hours={ttl:g} 早于 --eta-hours={eta_hours:g}，TTL 不得短于 ETA")
        if not args.parallel:
            dup_lease = _live_lease_for(reg, args.experiment, t)
            if dup_lease:
                _die(lease.EXIT_DUPLICATE,
                     f"experiment={args.experiment} 已有未释放租约 {dup_lease['id']}"
                     f"（host={dup_lease['host']}，{lease.lease_health(dup_lease, t)}）；"
                     f"同一实验默认不并行，确需并行加 --parallel。")
            dup_job = _active_job_for(reg, args.experiment)
            if dup_job:
                _die(lease.EXIT_DUPLICATE,
                     f"experiment={args.experiment} 已在队列任务 {dup_job['id']}"
                     f"（{dup_job['state']}，host={dup_job.get('host') or 'any'}）；"
                     f"确需并行加 --parallel。")
        res = lease._reservation(reg, host_scope) if host_scope != "any" else None
        if res:
            _die(lease.EXIT_RESERVED,
                 f"主机 {host_scope} 已预约释放，禁止排新实验（reason={res.get('reason') or '-'}）；"
                 f"请改用 --host any 或取消目标主机。")
        if host_scope != "any" and not _host_meta(reg, host_scope)["enabled"]:
            _die(2, f"主机 {host_scope} 已在 registry 停用（通常已 retire-done），"
                    f"固定到该主机的队列任务不会被分配；请改用 --host any，"
                    f"或重新 `host prepare/register --enable`。临时手工操作可显式 acquire --host {host_scope}。")
        job_id = f"Q{int(q['next_id']):04d}"
        q["next_id"] = int(q["next_id"]) + 1
        job = {
            "id": job_id,
            "state": QUEUED,
            "experiment": args.experiment,
            "run": args.run or "",
            "log": args.log or "",
            "note": args.note or "",
            "host": host_scope,
            "tags": tags,
            "parallel": bool(args.parallel),
            "eta_hours": eta_hours,
            "ttl_hours": ttl,
            "code_rev": lease._git_rev(),
            "submitted_by": lease._session_id(),
            "submitted_at": _iso(t),
            "expires_at": _iso(t + dt.timedelta(hours=args.max_wait_hours)),
            "assigned_at": None,
            "assigned_host": None,
            "lease_id": None,
            "finished_at": None,
            "finish_reason": None,
        }
        q["jobs"].append(job)
        position = _job_position(reg, job_id)
        reg.save()
    json_mode = bool(args.wait and args.json)
    out_stream = sys.stderr if json_mode else sys.stdout
    print(f"已入队 {job_id}：position={position} experiment={args.experiment} "
          f"host={host_scope}{'/' + ','.join(tags) if tags else ''} ETA={eta_hours:g}h "
          f"最长等待={args.max_wait_hours:g}h", file=out_stream)
    print(f"  领取租约：python dev/autodl_queue.py queue wait --id {job_id}", file=out_stream)
    if not args.no_autostart:
        _ensure_daemon(args, quiet=json_mode)
    if args.wait:
        args.timeout_hours = args.max_wait_hours
        return _wait_job(args, job_id)


def _job_view(reg, job):
    return dict(job, position=_job_position(reg, job["id"]))


def cmd_queue_list(reg, args):
    t = _now()
    jobs = _jobs(reg)
    rows = jobs if args.all else [j for j in jobs if j["state"] in (QUEUED, ASSIGNED)]
    if args.json:
        print(json.dumps({
            "queue": {"next_id": _ensure_queue(reg)["next_id"],
                      "last_tick_at": _read_heartbeat(args.registry)
                      or _ensure_queue(reg).get("last_tick_at")},
            "jobs": [_job_view(reg, j) for j in rows],
        }, ensure_ascii=False, indent=2))
        return
    print(f"队列（{reg.path}）；守护进程：{_daemon_status(args.registry)['state']}"
          f"；最近调度：{_read_heartbeat(args.registry) or _ensure_queue(reg).get('last_tick_at') or '-'}\n")
    if not rows:
        print("（队列为空）")
        return
    print(f"{'pos':>3} {'id':<6} {'state':<9} {'experiment':<26} {'run':<20} "
          f"{'host':<12} {'tags':<14} {'eta':>6} {'lease':<7} {'wait/at':<12} log")
    for job in rows:
        pos = _job_position(reg, job["id"])
        host_req = job.get("host") or "any"
        if job["state"] == ASSIGNED and job.get("assigned_host"):
            host_req = f"{job['assigned_host']}"
        when = job.get("assigned_at") if job["state"] == ASSIGNED else job.get("submitted_at")
        wait_min = ""
        start = _ts(job.get("submitted_at"))
        if start and job["state"] == QUEUED:
            wait_min = f"{(t - start).total_seconds() / 60.0:.1f}m"
        elif start:
            end = _ts(job.get("finished_at")) or t
            wait_min = f"{(end - start).total_seconds() / 60.0:.1f}m"
        tail = ""
        if job.get("finish_reason"):
            tail = f"  reason={job['finish_reason']}"
        print(f"{str(pos or '-'):>3} {job['id']:<6} {job['state']:<9} "
              f"{job.get('experiment') or '-':<26} {job.get('run') or '-':<20} "
              f"{host_req:<12} {','.join(job.get('tags') or []) or '-':<14} "
              f"{job.get('eta_hours', 0):>5.1f}h {job.get('lease_id') or '-':<7} "
              f"{wait_min:<12} {job.get('log') or '-'}{tail}")
    print("\n（queued=排队中；assigned=已赋租约待执行/释放；done/canceled/expired 用 --all 查看）")


def cmd_queue_cancel(reg, args):
    job = _select_job(reg, args)
    t = _now()
    if job["state"] in TERMINAL:
        _die(2, f"任务 {job['id']} 已终结（{job['state']}），无需取消")
    if job["state"] == QUEUED:
        job["state"] = CANCELED
        job["finished_at"] = _iso(t)
        job["finish_reason"] = "canceled"
        reg.save()
        print(f"已取消排队任务 {job['id']}（未分配主机）")
        return
    lease_obj = next((x for x in reg.data["leases"] if x["id"] == job.get("lease_id")), None)
    if not args.force:
        _die(1, f"任务 {job['id']} 已分配主机 {job.get('assigned_host')}（租约 {job.get('lease_id')}），"
                f"取消前需显式释放该租约：\n"
                f"  python dev/autodl_lease.py release --id {job.get('lease_id')}\n"
                f"或确需直接取消并释放加 --force。")
    if lease_obj and not lease_obj.get("released_at"):
        lease._release(lease_obj, t, "queue_cancel")
    job["state"] = CANCELED
    job["finished_at"] = _iso(t)
    job["finish_reason"] = "canceled_force"
    reg.save()
    print(f"已强制取消 {job['id']} 并释放租约 {job.get('lease_id')}"
          f"（主机 {job.get('assigned_host')}）；可用 autodl_lease.py list 确认。")


def _wait_job(args, job_id):
    """阻塞直到 job 被分配 / 终结；等待超时或中断会取消仍排队的任务。"""
    use_json = bool(getattr(args, "json", False))
    last_daemon_check = -1e9
    last_pos = None
    last_progress_print = -1e9
    try:
        while True:
            with lease.Registry(args.registry) as reg:
                _ensure_queue(reg)
                job = _find_job(_jobs(reg), job_id)
                if not job:
                    _die(2, f"队列任务 {job_id} 不存在")
                snapshot = _job_view(reg, job)
                state = job["state"]
                lease_obj = next((dict(x) for x in reg.data["leases"]
                                  if x["id"] == job.get("lease_id")), None)
            if state == ASSIGNED and lease_obj and not lease_obj.get("released_at"):
                _print_job_assignment(snapshot, lease_obj, use_json=use_json)
                return 0
            if state in TERMINAL or (state == ASSIGNED and lease_obj and lease_obj.get("released_at")):
                msg = (f"任务 {job_id} 未在等待期间拿到可用租约：state={state} "
                       f"reason={snapshot.get('finish_reason') or '-'}")
                if use_json:
                    print(json.dumps({"job": snapshot, "lease": lease_obj}, ensure_ascii=False, indent=2))
                _die(1, msg)
            timeout_h = getattr(args, "timeout_hours", DEFAULT_WAIT_TIMEOUT_HOURS)
            submitted = _ts(snapshot.get("submitted_at"))
            if timeout_h and submitted:
                waited_h = (_now() - submitted).total_seconds() / 3600.0
                if waited_h >= timeout_h:
                    _cancel_if_queued(args.registry, job_id, "wait_timeout")
                    if use_json:
                        print(json.dumps({"job": snapshot, "lease": None}, ensure_ascii=False, indent=2))
                    _die(1, f"等待任务 {job_id} 超过 {timeout_h:g}h 仍未分配到主机，已取消排队。"
                            f"当前队列：python dev/autodl_queue.py queue list")
            now_mono = time.monotonic()
            if not getattr(args, "no_autostart", False) and now_mono - last_daemon_check > 10:
                _ensure_daemon(args, quiet=True)
                last_daemon_check = now_mono
            pos = snapshot.get("position")
            if pos != last_pos or now_mono - last_progress_print > 15:
                print(f"等待 {job_id} 分配主机… position={pos or '-'} "
                      f"（experiment={snapshot.get('experiment')}）", file=sys.stderr, flush=True)
                last_pos = pos
                last_progress_print = now_mono
            time.sleep(float(getattr(args, "poll_seconds", DEFAULT_POLL_SECONDS)))
    except KeyboardInterrupt:
        _cancel_if_queued(args.registry, job_id, "wait_interrupted")
        _die(130, f"\n已中断等待并取消仍排队的任务 {job_id}")


def _cancel_if_queued(registry_path, job_id, reason):
    try:
        with lease.Registry(registry_path) as reg:
            _ensure_queue(reg)
            job = _find_job(_jobs(reg), job_id)
            if job and job["state"] == QUEUED:
                job["state"] = CANCELED
                job["finished_at"] = _iso(_now())
                job["finish_reason"] = reason
                reg.save()
    except Exception:
        pass


# ---------------------------------------------------------------- 统一状态视图
def cmd_board(reg, args):
    t = _now()
    hosts = lease.parse_hosts(args.env)
    reservations = reg.data.get("reservations") or {}
    daemon = _daemon_status(args.registry)
    q = _ensure_queue(reg)
    live_leases = [x for x in reg.data["leases"] if lease.lease_state(x, t) != lease.RELEASED]
    q_jobs = _jobs(reg)
    last_tick = _read_heartbeat(args.registry) or q.get("last_tick_at")
    if args.json:
        host_rows = []
        for name in list(hosts) + sorted(set((reg.data.get("hosts") or {})) - set(hosts)):
            meta = _host_meta(reg, name)
            leases = [dict(x, health=lease.lease_health(x, t))
                      for x in live_leases if x["host"] == name]
            assigned_jobs = [j["id"] for j in q_jobs
                             if j["state"] == ASSIGNED and j.get("assigned_host") == name]
            host_rows.append({
                "host": name, "in_env": name in hosts, **meta,
                "reserved_release": reservations.get(name),
                "leases": leases,
                "assigned_jobs": assigned_jobs,
                "state": RESERVED_STATE if name in reservations else (
                    leases[0]["health"] if leases else "free"),
            })
        print(json.dumps({
            "daemon": daemon,
            "last_tick_at": last_tick,
            "hosts": host_rows,
            "queue": [_job_view(reg, j) for j in q_jobs],
        }, ensure_ascii=False, indent=2))
        return
    print(f"主机档案：{args.env}    租约/队列表：{reg.path}")
    if daemon["state"] == "running":
        print(f"队列守护：running pid={daemon.get('pid') or '-'}  last_tick={last_tick or '-'}")
    else:
        print(f"队列守护：stopped  last_tick={last_tick or '-'}  "
              f"（python dev/autodl_queue.py queue start 或 submit 自动拉起）")
    print()
    print(f"{'host':<12} {'en':<3} {'tags':<18} {'state':<18} {'lease':<7} {'experiment':<24} "
          f"{'run':<18} {'eta':>7} {'dur':>6}  detail")
    known = list(hosts)
    for name in sorted(set((reg.data.get("hosts") or {})) - set(hosts)):
        known.append(name)
    for name in known:
        meta = _host_meta(reg, name)
        res = reservations.get(name)
        leases = [x for x in live_leases if x["host"] == name]
        if res and not leases:
            state = RESERVED_STATE
            detail = f"reason={res.get('reason') or '-'} deadline={res.get('deadline') or '-'}"
            ri = res.get("retire") or {}
            if ri.get("archive_dest"):
                detail += f" archive={ri['archive_dest']}"
            print(f"{name:<12} {'yes' if meta['enabled'] else 'no':<3} "
                  f"{','.join(meta['tags']) or '-':<18} {state:<18} {'-':<7} {'-':<24} "
                  f"{'-':<18} {'-':>7} {'-':>6}  {detail}")
            continue
        if not leases:
            detail = meta["note"] or "-"
            lp = meta.get("last_prepare")
            if lp and lp.get("at"):
                detail += f" prepared={lp['at']} cuda_extra={lp.get('cuda_extra') or '-'}"
            detail += _data_brief(meta)
            if name not in hosts:
                if meta["enabled"]:
                    detail = "⚠ 不在 .env.autodl；" + detail
                else:
                    detail = "已停用/退役，.env.autodl 未保留连接档案；" + detail
            print(f"{name:<12} {'yes' if meta['enabled'] else 'no':<3} "
                  f"{','.join(meta['tags']) or '-':<18} {'free':<18} {'-':<7} {'-':<24} "
                  f"{'-':<18} {'-':>7} {'-':>6}  {detail}")
            continue
        for lease_obj in leases:
            health = lease.lease_health(lease_obj, t)
            eta_ts = _ts(lease_obj.get("expected_done_at"))
            eta = "-" if not eta_ts else f"{(eta_ts - t).total_seconds() / 3600:+.1f}h"
            dur = lease._age_str((lease._duration_min(lease_obj, t) or 0.0) * 60.0)
            state = RESERVED_STATE if res else health
            detail = f"mode={lease_obj.get('mode') or 'manual'}"
            if res:
                detail += (f" lease_health={health} reason={res.get('reason') or '-'} "
                           f"deadline={res.get('deadline') or '-'}")
            if lease_obj.get("queue_job"):
                detail += f" job={lease_obj['queue_job']}"
            detail += _data_brief(meta)
            if lease_obj.get("probe"):
                detail += f" probe={lease._probe_note(lease_obj['probe'])}"
            print(f"{name:<12} {'yes' if meta['enabled'] else 'no':<3} "
                  f"{','.join(meta['tags']) or '-':<18} {state:<18} {lease_obj['id']:<7} "
                  f"{lease_obj.get('experiment') or '-':<24} "
                  f"{lease_obj.get('run') or '-':<18} {eta:>7} {dur:>6}  {detail}")
    if reservations:
        print()
        for host, res in sorted(reservations.items()):
            print(f"⚠ {host} 预约释放：reason={res.get('reason') or '-'} at={res.get('created_at') or '-'}")
    print()
    recent = q_jobs if args.all else [j for j in q_jobs if j["state"] in (QUEUED, ASSIGNED)]
    if recent:
        print("队列：")
        for job in recent:
            pos = _job_position(reg, job["id"])
            host_req = job.get("assigned_host") if job["state"] == ASSIGNED else (job.get("host") or "any")
            extra = f" reason={job['finish_reason']}" if job.get("finish_reason") else ""
            print(f"  {job['id']} {job['state']:<8} pos={str(pos or '-'):<3} "
                  f"{job.get('experiment') or '-':<26} {job.get('run') or '-':<18} "
                  f"-> {host_req or 'any'} lease={job.get('lease_id') or '-'}{extra}")
    else:
        print("队列：（空）")
    suspects = [x for x in live_leases if lease.lease_health(x, t) in lease.SUSPECT]
    if suspects:
        print()
        for x in suspects:
            print(f"⚠ 可疑租约 {x['id']} {x['host']} {lease.lease_health(x, t)} "
                  f"experiment={x.get('experiment') or '-'} "
                  f"probe={lease._probe_note(x.get('probe'))}")
        print("  守护进程会自动按 verify 规则探测并回收；也可手动 "
              "`python dev/autodl_lease.py verify --all`。")


# ---------------------------------------------------------------- 调度器守护进程
def _daemon_paths(registry_path):
    base = Path(registry_path).resolve().parent
    return (base / "queue-daemon.pid",
            base / "queue-daemon.lock",
            base / "queue-daemon.log")


def _heartbeat_path(registry_path):
    return Path(registry_path).resolve().parent / "queue-daemon.heartbeat"


def _read_heartbeat(registry_path):
    try:
        return _heartbeat_path(registry_path).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _write_heartbeat(registry_path):
    try:
        _heartbeat_path(registry_path).write_text(_iso(_now()), encoding="utf-8")
    except OSError:
        pass


def _daemon_status(registry_path):
    pid_path, lock_path, _ = _daemon_paths(registry_path)
    running = False
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
        except BlockingIOError:
            running = True
    pid = None
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid = None
    if running:
        if pid is None:
            pid = "?"
        return {"state": "running", "pid": pid}
    return {"state": "stopped", "pid": None}


_DROP_ENV_EXACT = {
    "LD_PRELOAD", "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS",
    "DESKTOP_SESSION", "GNOME_DESKTOP_SESSION_ID", "XDG_CURRENT_DESKTOP",
    "QT_ACCESSIBILITY", "GTK_MODULES", "GIO_LAUNCHED_DESKTOP_FILE",
    "GIO_LAUNCHED_DESKTOP_FILE_PID", "MANAGERPID", "MANAGERPIDFDID",
    "MEMORY_PRESSURE_WATCH", "MEMORY_PRESSURE_WRITE", "INVOCATION_ID",
    "JOURNAL_STREAM", "SYSTEMD_EXEC_PID",
}
_DROP_ENV_PREFIXES = ("VSCODE_", "ICUBE_", "ELECTRON_", "CHROME_", "TRAE_SANDBOX_", "TOOLHOST_")


def _daemon_env(log_path=None):
    """清理守护进程继承的 GUI / sandbox 环境，避免子进程在日志里刷 crashpad 噪声。"""
    env = os.environ.copy()
    for key in list(env):
        if key in _DROP_ENV_EXACT or key.startswith(_DROP_ENV_PREFIXES):
            env.pop(key, None)
    if log_path is not None:
        env["AUTODL_QUEUE_LOG_PATH"] = str(log_path)
    return env


def _rotate_log_file(path, max_bytes=DEFAULT_LOG_MAX_BYTES):
    """超过大小阈值时把日志轮转为 path.1；返回备份路径，未轮转返回 None。"""
    path = Path(path)
    try:
        if not path.exists() or path.stat().st_size < max_bytes:
            return None
        backup = path.with_name(path.name + ".1")
        os.replace(path, backup)
        return backup
    except OSError:
        return None


def _maybe_rotate_daemon_log(max_bytes=DEFAULT_LOG_MAX_BYTES):
    """后台 daemon 自己的日志轮转：轮转后把 stdout/stderr 重新指向新日志文件。"""
    log_path = os.environ.get("AUTODL_QUEUE_LOG_PATH")
    if not log_path:
        return False
    try:
        if not Path(log_path).exists() or Path(log_path).stat().st_size < max_bytes:
            return False
        sys.stdout.flush()
        sys.stderr.flush()
        if _rotate_log_file(log_path, max_bytes=max_bytes) is None:
            return False
        fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
        return True
    except OSError:
        return False


def _ensure_daemon(args, quiet=False):
    """确保守护进程在跑；未跑则后台拉起。返回是否新拉起。"""
    if _daemon_status(args.registry)["state"] == "running":
        return False
    pid_path, lock_path, log_path = _daemon_paths(args.registry)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--registry", str(Path(args.registry).resolve()),
        "--env", str(Path(args.env).resolve()),
        "queue", "serve",
        "--interval", str(float(getattr(args, "interval", DEFAULT_INTERVAL))),
        "--probe-interval", str(float(getattr(args, "probe_interval", DEFAULT_PROBE_INTERVAL))),
        "--probe-timeout", str(int(getattr(args, "probe_timeout", lease.DEFAULT_PROBE_TIMEOUT))),
        "--grace-minutes", str(float(getattr(args, "grace_minutes", lease.DEFAULT_REAP_GRACE_MINUTES))),
    ]
    with open(log_path, "a", encoding="utf-8") as log_fh:
        subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                         stdout=log_fh, stderr=subprocess.STDOUT,
                         start_new_session=True, env=_daemon_env(log_path))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = _daemon_status(args.registry)
        if st["state"] == "running":
            if not quiet:
                print(f"已自动启动队列守护进程 pid={st['pid']}（日志 {log_path}）")
            return True
        time.sleep(0.1)
    _die(1, f"无法启动队列守护进程；请查看日志 {log_path} 或前台运行："
            f"python dev/autodl_queue.py queue serve")


def cmd_queue_start(reg, args):
    spawned = _ensure_daemon(args)
    st = _daemon_status(args.registry)
    if spawned:
        print(f"队列守护进程已启动 pid={st['pid']} interval={args.interval:g}s")
    else:
        print(f"队列守护进程已在运行 pid={st['pid']}")


def cmd_queue_stop(reg, args):
    st = _daemon_status(args.registry)
    if st["state"] != "running":
        print("队列守护进程未运行")
        return
    pid = st["pid"]
    if not isinstance(pid, int):
        _die(1, f"守护进程锁被占用但 pid 文件无效（pid={pid}）；请检查 {st}")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        print(f"进程 {pid} 已不存在，清理完成")
        return
    deadline = time.monotonic() + DAEMON_STOP_GRACE_SECONDS
    while time.monotonic() < deadline:
        if _daemon_status(args.registry)["state"] != "running":
            print(f"队列守护进程已停止（pid={pid}）")
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    time.sleep(0.2)
    print(f"队列守护进程未在 {DAEMON_STOP_GRACE_SECONDS:g}s 内退出，已强制终止 pid={pid}")


class _ProbeRunner:
    """后台并行探测可疑租约；daemon 主循环只提交任务与收集结果，不被 ssh 阻塞。"""

    def __init__(self, max_workers=DEFAULT_PROBE_WORKERS):
        self._items = _queue.Queue()
        self._done = _queue.Queue()
        self._lock = threading.Lock()
        self._inflight = set()
        self._stop = threading.Event()
        for idx in range(max(1, int(max_workers))):
            threading.Thread(target=self._worker, name=f"queue-probe-{idx}",
                             daemon=True).start()

    def _worker(self):
        while not self._stop.is_set():
            try:
                item = self._items.get(timeout=0.5)
            except _queue.Empty:
                continue
            lease_id, profile, log_path, timeout, prev_probe = item
            try:
                probe = lease._probe_remote(profile, log_path, timeout, prev_probe)
            except Exception as exc:  # 探测异常转为 unreachable，不拖垮 daemon
                probe = {"at": lease._iso(lease._now()), "verdict": "unreachable",
                         "detail": f"probe error: {exc}"}
            self._done.put((lease_id, probe))

    def submit(self, target):
        lid = target["lease_id"]
        with self._lock:
            if lid in self._inflight:
                return False
            self._inflight.add(lid)
        self._items.put((lid, target["profile"], target.get("log") or "",
                         target["timeout"], target.get("prev_probe")))
        return True

    def active_ids(self):
        with self._lock:
            return set(self._inflight)

    def poll(self):
        done = []
        while True:
            try:
                lid, probe = self._done.get_nowait()
            except _queue.Empty:
                break
            with self._lock:
                self._inflight.discard(lid)
            done.append((lid, probe))
        return done

    def shutdown(self):
        self._stop.set()


def _probe_due_seconds(x, args):
    base = float(getattr(args, "probe_interval", DEFAULT_PROBE_INTERVAL))
    streak = max(int(x.get("probe_fail_streak") or 0), 0)
    if streak <= 1:
        return base
    return min(base * (2 ** min(streak - 1, 4)), DEFAULT_PROBE_BACKOFF_MAX)


def _probe_due(x, now, args):
    probe_at = _ts(x.get("probe_at"))
    if not probe_at:
        return True
    return (now - probe_at).total_seconds() >= _probe_due_seconds(x, args)


def _prune_registry(reg, t, keep_days=DEFAULT_PRUNE_KEEP_DAYS):
    """清理超过保留期的已释放租约与已终结队列任务；返回 (dropped_leases, dropped_jobs)。"""
    cutoff = t - dt.timedelta(days=float(keep_days))
    leases = reg.data.get("leases") or []
    keep_leases, dropped_l = [], 0
    for x in leases:
        rel = _ts(x.get("released_at"))
        if rel is not None and rel < cutoff:
            dropped_l += 1
        else:
            keep_leases.append(x)
    q = _ensure_queue(reg)
    keep_jobs, dropped_j = [], 0
    for j in q.get("jobs") or []:
        fin = _ts(j.get("finished_at"))
        if j.get("state") in TERMINAL and fin is not None and fin < cutoff:
            dropped_j += 1
        else:
            keep_jobs.append(j)
    if dropped_l:
        reg.data["leases"] = keep_leases
    if dropped_j:
        q["jobs"] = keep_jobs
    return dropped_l, dropped_j


def _tick(args, probe_runner=None):
    """一次调度循环：提交/收集可疑租约探测 → 结算/过期/分配；返回变更说明。

    探测默认在后台线程并行执行（probe_runner），调度循环不等待 ssh；未传 probe_runner
    时同步探测（便于单测/单次调用）。
    """
    notes = []
    now = _now()
    # 阶段 1：锁内挑出需要探测的可疑租约（快照），避免持锁做 ssh
    targets = []
    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        profiles = lease.parse_profiles(args.env)
        inflight = probe_runner.active_ids() if probe_runner is not None else set()
        for x in reg.data["leases"]:
            if x.get("released_at"):
                continue
            if x["id"] in inflight:
                continue
            health = lease.lease_health(x, now)
            if health not in lease.SUSPECT:
                continue
            if not _probe_due(x, now, args):
                continue
            profile = profiles.get(x["host"])
            if not profile:
                continue
            targets.append({"lease_id": x["id"], "host": x["host"],
                            "log": x.get("log") or "", "profile": profile,
                            "timeout": args.probe_timeout,
                            "prev_probe": x.get("probe")})
    # 阶段 2：锁外探测（后台线程或同步）
    probes = []
    if probe_runner is not None:
        for tgt in targets:
            probe_runner.submit(tgt)
        probes = probe_runner.poll()
    else:
        for tgt in targets:
            probes.append((tgt["lease_id"], lease._probe_remote(
                tgt["profile"], tgt["log"], tgt["timeout"], tgt["prev_probe"])))
    # 阶段 3：锁内结算探测、过期排队、回收任务、FIFO 分配
    with lease.Registry(args.registry) as reg:
        q = _ensure_queue(reg)
        t = _now()
        changed = False
        leases_by_id = {x["id"]: x for x in reg.data["leases"]}
        for lease_id, probe in probes:
            x = leases_by_id.get(lease_id)
            if not x or x.get("released_at"):
                continue
            health = lease.lease_health(x, t)
            if health not in lease.SUSPECT:
                continue
            old_verdict = (x.get("probe") or {}).get("verdict")
            allow_reap = lease.lease_reapable(x, health)
            outcome, idle_min = lease._settle_probe(reg, x, probe, args.grace_minutes,
                                                    allow_reap=allow_reap, save=False)
            changed = True
            new_verdict = probe.get("verdict")
            if outcome == "reaped":
                notes.append(f"回收孤儿租约 {x['id']}（{x['host']}，远端 idle，"
                             f"{lease._probe_note(probe)}）")
            elif new_verdict == "unreachable":
                if old_verdict != "unreachable":
                    streak = int(x.get("probe_fail_streak") or 0)
                    notes.append(f"租约 {x['id']}（{x['host']}）远端 unreachable，退避探测"
                                 f"（第 {streak} 次；{lease._probe_note(probe)}）")
            elif outcome == "idle_pending" and old_verdict not in ("idle", "stale_python"):
                wait = max(args.grace_minutes - (idle_min or 0.0), 0.0)
                label = "stale_python" if new_verdict == "stale_python" else "idle"
                suffix = (f"{wait:.0f}m 后满足 grace 回收" if allow_reap
                          else f"当前 {health} 暂不满足回收条件")
                notes.append(f"租约 {x['id']}（{x['host']}）远端 {label}，等待二次观测"
                             f"（{suffix}；{lease._probe_note(probe)}）")
            elif outcome == "busy" and old_verdict in ("idle", "stale_python", "unreachable"):
                notes.append(f"租约 {x['id']}（{x['host']}）恢复 busy（{lease._probe_note(probe)}）")
            if new_verdict == "stale_python" and outcome != "reaped":
                stale_since = _ts(x.get("stale_since"))
                if (stale_since
                        and (t - stale_since).total_seconds() >= lease.STALE_PYTHON_ALERT_MINUTES * 60
                        and not x.get("stale_alerted_at")):
                    x["stale_alerted_at"] = _iso(t)
                    notes.append(f"长期 stale_python 租约 {x['id']}（{x['host']}）持续 "
                                 f"{(t - stale_since).total_seconds() / 60:.0f}min："
                                 f"{lease._probe_note(probe)}")
        # 过期未分配任务
        for job in q["jobs"]:
            if job["state"] == QUEUED:
                exp = _ts(job.get("expires_at"))
                if exp and t > exp:
                    job["state"] = EXPIRED
                    job["finished_at"] = _iso(t)
                    job["finish_reason"] = "max_wait_exceeded"
                    changed = True
                    notes.append(f"排队任务 {job['id']} 超过最长等待，已过期取消")
            elif job["state"] == ASSIGNED:
                lease_obj = leases_by_id.get(job.get("lease_id"))
                if lease_obj is None or lease_obj.get("released_at"):
                    job["state"] = DONE
                    job["finished_at"] = (lease_obj or {}).get("released_at") or _iso(t)
                    job["finish_reason"] = (lease_obj or {}).get("released_reason") or "lease_gone"
                    changed = True
                    notes.append(f"任务 {job['id']} 结算为 done（租约 "
                                 f"{job.get('lease_id')} 已释放）")
        # 定期清理很旧的已释放租约/已终结任务，避免 registry 无限膨胀
        last_prune = _ts(q.get("last_prune_at"))
        if last_prune is None or (t - last_prune).total_seconds() >= DEFAULT_PRUNE_INTERVAL_HOURS * 3600:
            dropped_l, dropped_j = _prune_registry(reg, t)
            q["last_prune_at"] = _iso(t)
            changed = True
            if dropped_l or dropped_j:
                notes.append(f"registry prune：清理 {dropped_l} 条已释放租约、"
                             f"{dropped_j} 个已终结任务")
        # 逐台空闲主机按 FIFO 分配
        hosts = lease.parse_hosts(args.env)
        for host in hosts:
            meta = _host_meta(reg, host)
            if not meta["enabled"]:
                continue
            if lease._reservation(reg, host):
                continue
            if any(x["host"] == host and not x.get("released_at") for x in reg.data["leases"]):
                continue
            order = _queued_order(reg)
            picked = None
            for job in order:
                if job.get("host", "any") not in ("any", host):
                    continue
                if not set(job.get("tags") or []).issubset(set(meta["tags"])):
                    continue
                if not job.get("parallel"):
                    dup_lease = _live_lease_for(reg, job["experiment"], t)
                    # 只被已分配任务阻塞；同为 queued 的同名任务不能互相死锁，
                    # 让更早的任务先分配，后一个随后会被新租约阻塞。
                    dup_job = any(
                        j["id"] != job["id"] and j.get("experiment") == job["experiment"]
                        and j.get("state") == ASSIGNED for j in q["jobs"])
                    if dup_lease or dup_job:
                        continue
                picked = job
                break
            if not picked:
                continue
            lease_obj = lease.make_lease(
                reg, host, picked["experiment"], run=picked.get("run") or "",
                log=picked.get("log") or "", note=picked.get("note") or "",
                eta_hours=float(picked["eta_hours"]), ttl_hours=float(picked["ttl_hours"]),
                mode="manual", t=t, queue_job=picked["id"])
            picked["state"] = ASSIGNED
            picked["assigned_at"] = _iso(t)
            picked["assigned_host"] = host
            picked["lease_id"] = lease_obj["id"]
            changed = True
            notes.append(f"分配 {picked['id']} -> {host} 租约 {lease_obj['id']} "
                         f"experiment={picked['experiment']}")
        if changed:
            # 无变更的轮询不重写 registry（租约历史大，避免每 tick 全量落盘）
            q["last_tick_at"] = _iso(t)
            reg.save()
    return notes


def cmd_queue_serve(reg, args):
    pid_path, lock_path, _ = _daemon_paths(args.registry)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        _die(2, "队列守护进程已在运行（同一 registry 只允许一个 dispatcher）")
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    stop = threading.Event()

    def _handle(signum, _frame):
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _handle)
        except (ValueError, OSError):
            pass
    _maybe_rotate_daemon_log()
    print(f"[{_iso(_now())}] queue daemon 启动 pid={os.getpid()} registry={args.registry} "
          f"interval={args.interval:g}s probe_interval={args.probe_interval:g}s "
          f"probe_workers={DEFAULT_PROBE_WORKERS}", flush=True)
    runner = _ProbeRunner(max_workers=DEFAULT_PROBE_WORKERS)
    try:
        while not stop.is_set():
            try:
                for note in _tick(args, runner):
                    print(f"[{_iso(_now())}] {note}", flush=True)
                _write_heartbeat(args.registry)
                _maybe_rotate_daemon_log()
            except Exception:
                print(f"[{_iso(_now())}] tick 失败：\n{traceback.format_exc()}", flush=True)
            stop.wait(args.interval)
        print(f"[{_iso(_now())}] queue daemon 停止", flush=True)
    finally:
        runner.shutdown()
        try:
            if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_path.unlink()
        except OSError:
            pass
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
        lock_fh.close()


RESERVED_STATE = "reserved_release"


# ---------------------------------------------------------------- CLI
def _add_daemon_opts(parser):
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                        help=f"调度循环间隔秒数（默认 {DEFAULT_INTERVAL:g}）")
    parser.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL,
                        help=f"同一可疑租约的最小探测间隔秒数（默认 {DEFAULT_PROBE_INTERVAL:g}）")
    parser.add_argument("--probe-timeout", type=int, default=lease.DEFAULT_PROBE_TIMEOUT,
                        help=f"单次远端探测超时秒数（默认 {lease.DEFAULT_PROBE_TIMEOUT}）")
    parser.add_argument("--grace-minutes", type=float, default=lease.DEFAULT_REAP_GRACE_MINUTES,
                        help=f"两次 idle 观测的最小间隔分钟数（默认 {lease.DEFAULT_REAP_GRACE_MINUTES:g}）")


def _add_prepare_opts(parser):
    """host register / prepare 共用的远端环境准备参数。"""
    parser.add_argument("--remote-repo", default="",
                        help="远端仓库目录（默认读 .env.autodl 的 REMOTE_REPO，否则 /root/JEPA）")
    parser.add_argument("--remote-python", default="",
                        help="远端 Python（默认 REMOTE_PYTHON 或 <remote-repo>/.venv/bin/python）")
    parser.add_argument("--cuda-extra", choices=["auto", "cpu", "cu126", "cu130"], default="auto",
                        help="torch extra；auto=按远端 GPU compute_cap 选择 cu126/cu130，无 GPU 用 cpu")
    parser.add_argument("--no-sync", dest="sync", action="store_false", default=True,
                        help="跳过 rsync 代码同步（只建目录 + bootstrap + 验证）")
    parser.add_argument("--no-bootstrap", dest="bootstrap", action="store_false", default=True,
                        help="跳过 uv sync（只同步代码并验证现有 venv）")
    parser.add_argument("--lease-id", default="",
                        help="主机当前由你持有的租约 id（有未释放租约时必须显式匹配）")
    parser.add_argument("--allow-active", action="store_true", help="允许在主机有未释放租约时准备")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印将执行的远端命令，不联网不写入登记 / 元数据")
    parser.add_argument("--timeout", type=int, default=60, help="探测 / 验证 ssh 超时秒数（默认 60）")
    parser.add_argument("--sync-timeout", type=int, default=600, help="rsync 超时秒数（默认 600）")
    parser.add_argument("--bootstrap-timeout", type=int, default=1800,
                        help="远端 uv sync 超时秒数（默认 1800）")
    parser.add_argument("--data-mode", choices=["sync", "audit", "off"], default="sync",
                        help="训练数据：sync=缺失 parquet 优先从其他实例同步（默认），已有文件做引用检查；"
                             "audit=只盘点不复制；off=跳过")
    parser.add_argument("--dataset", action="append", choices=list(dataops.DATASET_SPECS),
                        default=[], help="检查/同步的数据集，可重复（默认 flickr30k + coco_captions）")
    parser.add_argument("--data-from", default="",
                        help="只允许作为数据源的主机 profile；默认从其他已登记实例中选择")
    parser.add_argument("--data-path", action="append", default=[], metavar="REMOTE_ABS_PATH",
                        help="额外从其他实例复制指定文件/目录，并保持源绝对路径（可重复）；"
                             "适合同步 Flickr30k/images、COCO images 等图片目录")
    parser.add_argument("--data-dir", default="",
                        help="parquet 标准目录（默认 <AUTODL_WORK_ROOT>/data）；--data-path 不受此目录影响")
    parser.add_argument("--data-max-gb", type=float, default=20.0,
                        help="单批/单路径传输上限 GB（默认 20；超大数据用控制台跨实例拷贝）")
    parser.add_argument("--data-timeout", type=int, default=1800,
                        help="单个数据文件/目录传输超时秒数（默认 1800）")
    parser.add_argument("--data-no-relay", action="store_true",
                        help="禁止本机 SSH 流中转（默认实例直传失败后允许，不经过本机磁盘）")
    parser.add_argument("--require-data", action="store_true",
                        help="数据检查不可用时让 prepare/register 失败（默认只警告，环境仍算准备成功）")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default=str(lease.DEFAULT_REGISTRY),
                   help="租约 / 队列表路径（默认 .trae/autodl/registry.json）")
    p.add_argument("--env", default=str(lease.DEFAULT_ENV),
                   help="主机档案文件（默认 .env.autodl）")
    sub = p.add_subparsers(dest="group", required=True)
    sub.required = True

    pb = sub.add_parser("board", help="统一状态视图：守护进程 / 主机 / 占用 / 队列 / 可疑租约")
    pb.add_argument("--all", action="store_true", help="队列包含已终结历史")
    pb.add_argument("--json", action="store_true", help="机器可读输出")
    pb.set_defaults(func=cmd_board)

    # —— host ——
    ph_group = sub.add_parser("host", help="主机统一登记与元数据管理（连接信息仍在 .env.autodl）")
    ph_sub = ph_group.add_subparsers(dest="cmd", required=True)
    phl = ph_sub.add_parser("list", help="列主机档案与登记元数据")
    phl.add_argument("--json", action="store_true")
    phl.set_defaults(func=cmd_host_list)
    phr = ph_sub.add_parser(
        "register", help="登记主机（默认连带远端环境准备）并更新元数据（tags / note / 启停）")
    phr.add_argument("--host", required=True, help="主机档案名（必须已存在于 .env.autodl）")
    phr.add_argument("--tags", default=None, help="逗号或空格分隔标签；空字符串清空")
    phr.add_argument("--note", default=None, help="备注；空字符串清空")
    phr.add_argument("--enable", action="store_true", help="启用该主机参与自动分配")
    phr.add_argument("--disable", action="store_true", help="停用该主机（不再分配给队列，且不做 prepare）")
    phr.add_argument("--skip-prepare", action="store_true",
                     help="只更新登记元数据；不执行远端环境 prepare")
    _add_prepare_opts(phr)
    phr.set_defaults(func=cmd_host_register)

    ppp = ph_sub.add_parser(
        "prepare", help="准备远端环境：探测 → rsync 代码 → uv sync（按 GPU 选 cu126/cu130）→ 验证 venv")
    ppp.add_argument("--host", required=True, help="主机档案名")
    _add_prepare_opts(ppp)
    ppp.set_defaults(func=cmd_host_prepare)

    ppr = ph_sub.add_parser(
        "retire", help="退租前准备：登记预约释放 → drain-check → 空闲时 drain-archive")
    ppr.add_argument("--host", required=True, help="主机档案名")
    ppr.add_argument("--reason", required=True, help="退租 / 释放原因")
    ppr.add_argument("--deadline", default="", help="预约截止时间（ISO8601，可选）")
    ppr.add_argument("--dest", default="",
                     help="本地归档目录（默认 experiments/<date>_retire-<host>/raw）")
    ppr.add_argument("--migrate-to", default="", help="约定迁移目标目录（写入预约信息，可选）")
    ppr.add_argument("--skip-archive", action="store_true", help="只做预约 + 空闲检查，不归档")
    ppr.add_argument("--allow-active", action="store_true", help="允许带未释放租约继续退租流程")
    ppr.add_argument("--run-glob", default="jepa_*", help="远端 /root/autodl-tmp 下 run 目录 glob")
    ppr.add_argument("--timeout", type=int, default=120, help="ssh / rsync 超时秒数（默认 120）")
    ppr.add_argument("--by", default="", help="预约人标识（默认取 TRAE_CHAT_SESSION_ID）")
    ppr.add_argument("--note", default="", help="补充备注")
    ppr.add_argument("--force", action="store_true", help="覆盖他人的预约释放")
    ppr.add_argument("--dry-run", action="store_true", help="只打印退租流程计划，不联网不写入")
    ppr.set_defaults(func=cmd_host_retire)

    prd = ph_sub.add_parser(
        "retire-done", help="关机 / 释放实例后注销预约释放并停用主机元数据")
    prd.add_argument("--host", required=True, help="主机档案名")
    prd.add_argument("--by", default="", help="操作人标识（默认取 TRAE_CHAT_SESSION_ID）")
    prd.add_argument("--force", action="store_true", help="取消他人的预约")
    prd.add_argument("--keep-enabled", action="store_true", help="注销预约后仍保持主机 enabled")
    prd.set_defaults(func=cmd_host_retire_done)

    # —— queue ——
    pq_group = sub.add_parser("queue", help="集中 FIFO 排队与自动分配租约")
    pq_sub = pq_group.add_subparsers(dest="cmd", required=True)

    pqs = pq_sub.add_parser("submit", help="提交任务到 FIFO 队列（默认 --host any）")
    pqs.add_argument("--experiment", required=True, help="实验 slug（与 experiments/ 目录或报告编号一致）")
    pqs.add_argument("--run", default="", help="具体 run 名（远程日志 / checkpoint 名）")
    pqs.add_argument("--log", default="", help="远程日志目录，便于定位与核验")
    pqs.add_argument("--note", default="", help="补充说明（如唯一变量、manifest）")
    pqs.add_argument("--host", default="any",
                     help="any=自动分配任意空闲机；或指定主机档案名")
    pqs.add_argument("--tag", action="append", default=[],
                     help="要求主机具备的标签，可重复传入（需全部匹配）")
    pqs.add_argument("--eta-hours", type=float, default=None,
                     help="预估完成时间（小时，从现在计）；省略时按候选主机最近租约中位时长给建议默认；TTL 默认 = ETA + 1h")
    pqs.add_argument("--ttl-hours", type=float, default=None,
                     help="租约有效期；默认 ETA + 1h，且不得短于 ETA")
    pqs.add_argument("--parallel", action="store_true",
                     help="允许同一 experiment 并行（默认拒绝，避免双开烧卡）")
    pqs.add_argument("--max-wait-hours", type=float, default=DEFAULT_WAIT_TIMEOUT_HOURS,
                     help=f"排队最长等待小时数，超时自动取消（默认 {DEFAULT_WAIT_TIMEOUT_HOURS:g}）")
    pqs.add_argument("--wait", action="store_true", help="提交后立即阻塞等待分配")
    pqs.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS,
                     help=f"--wait 轮询间隔秒数（默认 {DEFAULT_POLL_SECONDS:g}）")
    pqs.add_argument("--json", action="store_true", help="--wait 拿到租约后输出 JSON")
    pqs.add_argument("--no-autostart", action="store_true", help="不自动拉起守护进程")
    pqs.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help=argparse.SUPPRESS)
    pqs.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL, help=argparse.SUPPRESS)
    pqs.add_argument("--probe-timeout", type=int, default=lease.DEFAULT_PROBE_TIMEOUT, help=argparse.SUPPRESS)
    pqs.add_argument("--grace-minutes", type=float, default=lease.DEFAULT_REAP_GRACE_MINUTES,
                     help=argparse.SUPPRESS)
    pqs.set_defaults(func=cmd_queue_submit)

    pqw = pq_sub.add_parser("wait", help="阻塞等待指定队列任务拿到主机租约")
    pqw.add_argument("--id", default="", help="队列任务 id，如 Q0003")
    pqw.add_argument("--experiment", default="", help="按 experiment 定位（须唯一未终结）")
    pqw.add_argument("--timeout-hours", type=float, default=DEFAULT_WAIT_TIMEOUT_HOURS,
                     help=f"等待超时小时数（默认 {DEFAULT_WAIT_TIMEOUT_HOURS:g}，超时取消排队）")
    pqw.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS,
                     help=f"轮询间隔秒数（默认 {DEFAULT_POLL_SECONDS:g}）")
    pqw.add_argument("--json", action="store_true", help="拿到租约后输出 JSON")
    pqw.add_argument("--no-autostart", action="store_true", help="不自动拉起守护进程")
    pqw.add_argument("--interval", type=float, default=DEFAULT_INTERVAL, help=argparse.SUPPRESS)
    pqw.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL, help=argparse.SUPPRESS)
    pqw.add_argument("--probe-timeout", type=int, default=lease.DEFAULT_PROBE_TIMEOUT, help=argparse.SUPPRESS)
    pqw.add_argument("--grace-minutes", type=float, default=lease.DEFAULT_REAP_GRACE_MINUTES,
                     help=argparse.SUPPRESS)
    pqw.set_defaults(func=cmd_queue_wait)

    pql = pq_sub.add_parser("list", help="查看队列")
    pql.add_argument("--all", action="store_true", help="包含 done / canceled / expired 历史")
    pql.add_argument("--json", action="store_true")
    pql.set_defaults(func=cmd_queue_list)

    pqc = pq_sub.add_parser("cancel", help="取消排队任务；已分配任务需 --force 才释放租约")
    pqc.add_argument("--id", default="")
    pqc.add_argument("--experiment", default="")
    pqc.add_argument("--force", action="store_true", help="已分配任务也取消并释放其租约")
    pqc.set_defaults(func=cmd_queue_cancel)

    pqsrv = pq_sub.add_parser("serve", help="前台运行调度守护进程（通常由 start 自动拉起）")
    _add_daemon_opts(pqsrv)
    pqsrv.set_defaults(func=cmd_queue_serve)

    pqst = pq_sub.add_parser("start", help="后台启动调度守护进程（单实例）")
    _add_daemon_opts(pqst)
    pqst.set_defaults(func=cmd_queue_start)

    pqsp = pq_sub.add_parser("stop", help="停止调度守护进程")
    pqsp.set_defaults(func=cmd_queue_stop)

    return p


def cmd_queue_wait(_reg, args):
    with lease.Registry(args.registry) as reg:
        _ensure_queue(reg)
        job = _select_job(reg, args)
        job_id = job["id"]
    if not args.no_autostart:
        _ensure_daemon(args, quiet=True)
    return _wait_job(args, job_id)


# 这些命令自己管理锁 / 守护进程生命周期，主入口不能在外层再持锁（否则等待或拉起会阻塞）
_SELF_LOCKED = {
    ("queue", "submit"), ("queue", "wait"), ("queue", "serve"),
    ("queue", "start"), ("queue", "stop"),
    ("host", "register"), ("host", "prepare"), ("host", "retire"), ("host", "retire-done"),
}


def main():
    args = build_parser().parse_args()
    if (args.group, getattr(args, "cmd", None)) in _SELF_LOCKED:
        return args.func(None, args)
    with lease.Registry(args.registry) as reg:
        return args.func(reg, args)


if __name__ == "__main__":
    sys.exit(main() or 0)
