"""启动期内存护栏（cgroup v2）：允许吃 swap，但只挤自己、不挤编辑器。

由 ``scripts/install_python_guard.sh`` 以 ``jepa_mem_guard.py`` + ``.pth`` 注入
项目 venv 与用户 site-packages（不用 ``sitecustomize.py``：``/usr/lib/python*/
`` 下已有系统版本会抢先占位）。注入后任何走该解释器的 python 进程启动即生效，
CPU 冒烟、本地分析、pytest 全部同一套口径，不依赖调用方记得加参数。

每个进程进入自己的 cgroup ``user@<uid>.service/jepa-guard-<pid>``（同级目录，
父级已启用 memory 控制器；退出时回迁原 scope 并删除目录）：

- ``memory.max``（默认 12 GiB）：硬上限，超出先在组内回收/换出，回收不动才在**本
  cgroup 内** OOM，不触发整机 OOM，也就不会把 Trae 主进程及其它 agent 会话挤崩溃；
- ``memory.swap.max``（默认 8 GiB）：允许超额部分进入虚拟内存（swap）；
- ``memory.high`` 默认等于 ``memory.max``：提前节流在匿名页不可回收时会把进程卡在 D
  状态，而不是快速失败；需要平滑降速时再显式设 ``JEPA_MEM_HIGH_GB``；
- ``oom_score_adj=500``：即使落回整机回收，内核也优先挑本进程。

刻意**不设** ``RLIMIT_AS``：它限制虚拟地址空间，等于禁止使用 swap，会让 0.3B
只读探针（safetensors mmap + torch arena，虚拟峰值已超 9 GiB）随机失败。只有在
拿不到 cgroup 委派时才回退到 ``RLIMIT_AS = JEPA_MEM_AS_LIMIT_GB``（默认 20 GiB）。

另外每次启动把 ``pid/argv/cwd`` 记到 ``$JEPA_MEM_WATCH_DIR/launch.log``，RSS 越过
3/6/9/12 GiB 时把全部线程的 Python 调用栈与局部变量结构写到
``stack-<pid>-<GiB>.log``——整机 OOM 来不及留证据，这两个日志是唯一能指出
"哪一行在申请这块内存"的地方。

环境变量：``JEPA_MEM_MAX_GB`` / ``JEPA_MEM_HIGH_GB`` / ``JEPA_SWAP_MAX_GB`` /
``JEPA_MEM_AS_LIMIT_GB``（仅回退用）/ ``JEPA_MEM_LIMIT_GB``（旧名，等价于 max）/
``JEPA_MEM_GUARD=off``。任何一步失败都静默跳过：护栏本身不得阻断 python 启动。
"""

from __future__ import annotations

import atexit
import os
import resource
import sys
import threading
import time
import traceback

DEFAULT_MAX_GB = 12.0
DEFAULT_SWAP_MAX_GB = 8.0
DEFAULT_AS_LIMIT_GB = 20.0
WATCH_STEPS_GIB = (3.0, 6.0, 9.0, 12.0)
_PENDING = list(WATCH_STEPS_GIB)
_PENDING_LOCK = threading.Lock()
_PAGE = 4096
_OFF = {"off", "none", "disable", "0"}


def _env_gb(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(float(raw), 1.0)
    except ValueError:
        return default


def _max_gb() -> float:
    legacy = os.environ.get("JEPA_MEM_LIMIT_GB", "").strip()
    if legacy:
        try:
            return max(float(legacy), 1.0)
        except ValueError:
            pass
    return _env_gb("JEPA_MEM_MAX_GB", DEFAULT_MAX_GB)


def _guard_off() -> bool:
    return os.environ.get("JEPA_MEM_GUARD", "").strip().lower() in _OFF or \
        os.environ.get("JEPA_MEM_LIMIT_GB", "").strip().lower() in {"off", "none", "disable"}


def _watch_dir() -> str:
    return os.environ.get("JEPA_MEM_WATCH_DIR", "").strip() or "/tmp/jepa-memguard"


def _rss_bytes() -> int:
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return int(fh.read().split()[1]) * _PAGE
    except (OSError, ValueError, IndexError):
        return 0


def _delegated_root() -> str | None:
    """返回用户 systemd 服务的 cgroup 委派根。"""
    uid = os.getuid()
    direct = f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service"
    if os.path.isdir(direct):
        return direct
    try:
        with open("/proc/self/cgroup", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("0::"):
                    parts = line.strip().split("/")
                    for i, part in enumerate(parts):
                        if part.startswith("user@") and part.endswith(".service"):
                            return "/sys/fs/cgroup/" + "/".join(parts[1:i + 1])
    except OSError:
        pass
    return None


def _write(path: str, value: str) -> bool:
    try:
        with open(path, "w", encoding="ascii") as fh:
            fh.write(value)
        return True
    except OSError:
        return False


def _own_cgroup() -> str | None:
    """当前进程所在的 cgroup（cgroup v2 的 ``0::/path``）。"""
    try:
        with open("/proc/self/cgroup", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("0::"):
                    return line.strip().split("::", 1)[1]
    except OSError:
        pass
    return None


def _sweep_empty(root: str) -> None:
    """清掉之前进程留下的空 jepa-guard-* 目录（非空 rmdir 会失败，天然安全）。"""
    try:
        for name in os.listdir(root):
            if name.startswith("jepa-guard-"):
                try:
                    os.rmdir(os.path.join(root, name))
                except OSError:
                    pass
    except OSError:
        pass


def _enter_cgroup() -> str | None:
    """在用户委派根下建一个同级 cgroup（那里已启用 memory 控制器），并迁入本进程。"""
    root = _delegated_root()
    if root is None:
        return None
    original = _own_cgroup()
    _sweep_empty(root)
    own = os.path.join(root, f"jepa-guard-{os.getpid()}")
    try:
        os.makedirs(own, exist_ok=True)
    except OSError:
        return None
    max_gb = _max_gb()
    # memory.high 默认等于 max（不提前节流）：节流点在匿名页无法回收时会把进程
    # 卡在 D 状态慢慢饿死，而不是快速失败。需要平滑降速时才显式设 JEPA_MEM_HIGH_GB。
    high_gb = min(_env_gb("JEPA_MEM_HIGH_GB", max_gb), max_gb)
    swap_gb = _env_gb("JEPA_SWAP_MAX_GB", DEFAULT_SWAP_MAX_GB)
    if not _write(os.path.join(own, "memory.high"), str(int(high_gb * (1 << 30)))):
        _safe_rmdir(own)
        return None
    _write(os.path.join(own, "memory.max"), str(int(max_gb * (1 << 30))))
    _write(os.path.join(own, "memory.swap.max"), str(int(swap_gb * (1 << 30))))
    if not _write(os.path.join(own, "cgroup.procs"), str(os.getpid())):
        _safe_rmdir(own)
        return None

    def _leave() -> None:
        # 先回迁到原 scope（退出时不留孤儿进程在新 cgroup 里），再删目录。
        if original:
            _write("/sys/fs/cgroup" + original + "/cgroup.procs", str(os.getpid()))
        _safe_rmdir(own)

    atexit.register(_leave)
    return own


def _safe_rmdir(path: str) -> None:
    try:
        os.rmdir(path)
    except OSError:
        pass


def _apply_as_limit() -> float | None:
    """拿不到 cgroup 时的回退：限制虚拟地址空间（会禁用 swap 收益）。"""
    if "JEPA_MEM_LIMIT_GB" in os.environ:
        cap_gb = _max_gb()
    else:
        cap_gb = _env_gb("JEPA_MEM_AS_LIMIT_GB", DEFAULT_AS_LIMIT_GB)
    cap = int(cap_gb * (1 << 30))
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard == resource.RLIM_INFINITY or hard > cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
            return cap_gb
    except (ValueError, OSError):
        pass
    return None


def _apply_oom_priority() -> None:
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as fh:
            fh.write("500")
    except OSError:
        pass


def _append_launch_log(directory: str) -> None:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "launch.log")
    try:
        if os.path.getsize(path) > 256 * 1024:
            with open(path, encoding="utf-8", errors="replace") as fh:
                tail = fh.readlines()[-200:]
            with open(path, "w", encoding="utf-8") as fh:
                fh.writelines(tail)
    except OSError:
        pass
    argv = " ".join(sys.argv)[:600]
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%F %T')} pid={os.getpid()} ppid={os.getppid()} "
                     f"cwd={os.getcwd()} argv={argv}\n")
    except OSError:
        pass


def _locals_hint(frame) -> str:
    """只记录结构信息（张量形状/dtype、容器长度、标量），不触发自定义 __repr__。"""
    parts = []
    try:
        items = list(frame.f_locals.items())[:24]
    except Exception:
        return ""
    for name, value in items:
        try:
            shape = getattr(value, "shape", None)
            dtype = getattr(value, "dtype", None)
            if shape is not None and dtype is not None:
                parts.append(f"{name}=tensor{tuple(shape)}:{dtype}")
            elif isinstance(value, (list, tuple, dict, set, str, bytes)):
                parts.append(f"{name}={type(value).__name__}[{len(value)}]")
            elif isinstance(value, (int, float, bool)) or value is None:
                parts.append(f"{name}={value!r}")
        except Exception:
            continue
    return ", ".join(parts)


def _dump_stacks(directory: str, rss_gib: float, step: float) -> None:
    frames = sys._current_frames()
    blocks = []
    for tid, frame in frames.items():
        name = threading._active.get(tid, "?")  # noqa: SLF001 - 仅用于标注线程名
        try:
            stack = "".join(traceback.format_stack(frame, limit=60))
            hint = _locals_hint(frame)
        except Exception:
            stack, hint = "<unavailable>\n", ""
        blocks.append(f"--- thread {tid} ({name})\n{stack}"
                      + (f"    locals: {hint}\n" if hint else ""))
    text = [
        f"ts={time.strftime('%F %T')} pid={os.getpid()} ppid={os.getppid()} "
        f"rss={rss_gib:.2f}GiB step={step:g}GiB",
        f"argv={' '.join(sys.argv)[:600]}",
        f"cwd={os.getcwd()}",
        "",
        *blocks,
    ]
    path = os.path.join(directory, f"stack-{os.getpid()}-{int(step)}.log")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(text))


def _check(directory: str) -> None:
    rss = _rss_bytes() / float(1 << 30)
    while True:
        with _PENDING_LOCK:
            if not _PENDING or rss < _PENDING[0]:
                return
            step = _PENDING.pop(0)
        try:
            _dump_stacks(directory, rss, step)
        except Exception:
            pass


def _watch(directory: str) -> None:
    while True:
        with _PENDING_LOCK:
            if not _PENDING:
                return
        time.sleep(0.2)
        _check(directory)


def _apply() -> None:
    if _guard_off():
        return
    cgroup = None
    try:
        cgroup = _enter_cgroup()
    except Exception:
        cgroup = None
    as_limit = None if cgroup else _apply_as_limit()
    _apply_oom_priority()
    directory = _watch_dir()
    try:
        _append_launch_log(directory)
        threading.Thread(target=_watch, args=(directory,), daemon=True,
                         name="jepa-mem-guard").start()
        atexit.register(_check, directory)
    except Exception:
        pass
    if os.environ.get("JEPA_MEM_GUARD_VERBOSE", "").strip() not in {"", "0"}:
        where = cgroup if cgroup else (f"RLIMIT_AS={as_limit:g}GiB" if as_limit else "未生效")
        print(f"[memguard] max={_max_gb():g}GiB :: {where} :: watch={directory}",
              file=sys.stderr)


_apply()
