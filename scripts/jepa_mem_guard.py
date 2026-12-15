"""启动期内存护栏（cgroup v2）：允许吃 swap，但只挤自己、不挤编辑器。

由 ``scripts/install_python_guard.sh`` 以 ``jepa_mem_guard.py`` + ``.pth`` 注入
项目 venv 与用户 site-packages（不用 ``sitecustomize.py``：``/usr/lib/python*/
`` 下已有系统版本会抢先占位）。注入后任何走该解释器的 python 进程启动即生效，
CPU 冒烟、本地分析、pytest 全部同一套口径，不依赖调用方记得加参数。

每个进程进入共享父 slice 下自己的 cgroup ``jepa.slice/pid-<pid>``（退出时回迁原
scope 并删除目录）：

- 父 slice ``jepa.slice`` 的 ``memory.max``（默认 20 GiB）是**聚合上限**：单进程都
  没超限、但多个分析同时跑把整机吃满的情况，由这一层拦住，OOM 只发生在 slice 内；
  slice 的 ``memory.high`` 比 max 低 2 GiB，接近上限时先回收/换出，避免硬顶；
- ``memory.max``（默认 12 GiB）：单进程硬上限，先在组内回收/换出，回收不动才在**本
  cgroup 内** OOM，不触发整机 OOM；
- ``memory.swap.max``（默认 24 GiB，本机 swap 有 64 GiB）：允许超额部分进入虚拟内存，
  所以并发分析可以靠 swap 叠加而不是彼此抢物理内存；
- ``memory.high`` 默认等于单进程 ``memory.max``：提前节流在匿名页不可回收时会把进程
  卡在 D 状态，而不是快速失败；需要平滑降速时再显式设 ``JEPA_MEM_HIGH_GB``；
- ``oom_score_adj`` 起步 500，RSS 超过 2 GiB 升到 1000：整机回收时本进程一定排在
  Trae（固定 300 + 其内存占比）之前，宁可牺牲本地分析也不让编辑器被错杀；
- 给 ``app.slice``（Trae）与 ``session.slice``（桌面）写 ``memory.low`` 保底，
  压力下内核优先换出分析进程而不是编辑器/桌面。

**压力看门狗**（全局单例）：可用内存低于 ``JEPA_PANIC_FREE_GB``（1.5 GiB）、内存 PSI
full avg10 超过 ``JEPA_PANIC_PSI``（10%）或 swap 使用率超过 ``JEPA_PANIC_SWAP_PCT``
（80%）时，杀掉 slice 内占用最大的本地分析（≥1 GiB，间隔≥5 s），把内存让给编辑器。

刻意**不设** ``RLIMIT_AS``：它限制虚拟地址空间，等于禁止使用 swap，会让 0.3B
只读探针（safetensors mmap + torch arena，虚拟峰值已超 9 GiB）随机失败。只有在
拿不到 cgroup 委派时才回退到 ``RLIMIT_AS = JEPA_MEM_AS_LIMIT_GB``（默认 20 GiB）。

另外每次启动把 ``pid/argv/cwd/mode`` 记到 ``$JEPA_MEM_WATCH_DIR/launch.log``，RSS 越过
6/9/12 GiB 时把全部线程的 Python 调用栈与局部变量结构写到 ``stack-<pid>-<GiB>.log``
——整机 OOM 来不及留证据，这两个日志是唯一能指出"哪一行在申请这块内存"的地方。

环境变量：``JEPA_MEM_MAX_GB``（单进程）/ ``JEPA_TOTAL_MAX_GB``（聚合）/
``JEPA_MEM_HIGH_GB`` / ``JEPA_SWAP_MAX_GB`` / ``JEPA_TOTAL_SWAP_MAX_GB`` /
``JEPA_PANIC_FREE_GB`` / ``JEPA_PANIC_PSI`` / ``JEPA_PANIC_SWAP_PCT`` /
``JEPA_PANIC_VICTIM_GB`` / ``JEPA_PROTECT_APP_GB`` / ``JEPA_PROTECT_SESSION_GB`` /
``JEPA_MEM_AS_LIMIT_GB``（仅回退用）/ ``JEPA_MEM_LIMIT_GB``（旧名，等价于单进程 max）/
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
DEFAULT_TOTAL_MAX_GB = 20.0
DEFAULT_SWAP_MAX_GB = 24.0
DEFAULT_AS_LIMIT_GB = 20.0
DEFAULT_PANIC_FREE_GB = 1.5
DEFAULT_PANIC_PSI = 20.0
DEFAULT_PANIC_SWAP_PCT = 80.0
DEFAULT_PROTECT_APP_GB = 6.0
DEFAULT_PROTECT_SESSION_GB = 2.0
ESCALATE_GIB = 2.0
WATCH_STEPS_GIB = (6.0, 9.0, 12.0)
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
    """清掉之前进程留下的空目录（非空 rmdir 会失败，天然安全）。"""
    for base in (os.path.join(root, "jepa.slice"),
                 root):
        try:
            names = os.listdir(base)
        except OSError:
            continue
        for name in names:
            if name.startswith("jepa-guard-") or name.startswith("pid-"):
                try:
                    os.rmdir(os.path.join(base, name))
                except OSError:
                    pass


def _ensure_slice(root: str) -> str | None:
    """建共享父 slice 并设聚合上限：所有受管进程的合计内存不会挤爆整机。"""
    sl = os.path.join(root, "jepa.slice")
    try:
        os.makedirs(sl, exist_ok=True)
    except OSError:
        return None
    _write(os.path.join(sl, "cgroup.subtree_control"), "+memory")
    total_gb = _env_gb("JEPA_TOTAL_MAX_GB", DEFAULT_TOTAL_MAX_GB)
    total_swap_gb = _env_gb("JEPA_TOTAL_SWAP_MAX_GB", DEFAULT_SWAP_MAX_GB)
    # slice 的 high 只比 max 低 2 GiB：接近上限时先回收页面/换出，避免硬顶到
    # max 才突然 OOM；回收窗口很小，不会把进程长时间卡在 D 状态。
    _write(os.path.join(sl, "memory.high"), str(int(max(total_gb - 2.0, 1.0) * (1 << 30))))
    if not _write(os.path.join(sl, "memory.max"), str(int(total_gb * (1 << 30)))):
        return None
    _write(os.path.join(sl, "memory.swap.max"), str(int(total_swap_gb * (1 << 30))))
    return sl


def _enter_cgroup() -> str | None:
    """进入 ``jepa.slice/pid-<pid>``：先受聚合上限保护，再受单进程上限约束。"""
    root = _delegated_root()
    if root is None:
        return None
    original = _own_cgroup()
    sl = _ensure_slice(root)
    if sl is None:
        return None
    _sweep_empty(root)
    own = os.path.join(sl, f"pid-{os.getpid()}")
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
    _write(os.path.join(own, "memory.oom.group"), "1")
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


def _apply_oom_priority(score: int = 500) -> None:
    """把本进程排在编辑器之前被杀；吃内存到阈值后升到 1000，确保它是首选受害者。"""
    try:
        with open("/proc/self/oom_score_adj", "w", encoding="ascii") as fh:
            fh.write(str(score))
    except OSError:
        pass


def _append_launch_log(directory: str, mode: str) -> None:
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
                     f"mode={mode} cwd={os.getcwd()} argv={argv}\n")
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
    escalated = False
    while True:
        with _PENDING_LOCK:
            done = not _PENDING
        if done and escalated:
            return
        time.sleep(0.2)
        if not escalated and _rss_bytes() >= int(ESCALATE_GIB * (1 << 30)):
            # 真正的吃内存者必须排在 Trae（score≈300+其内存占比）之前，
            # 否则整机回收可能先挑中编辑器。
            _apply_oom_priority(1000)
            escalated = True
        if not done:
            _check(directory)


def _final_peak(directory: str) -> None:
    """退出兜底：只记 argv/rss（退出时主线程已在 atexit 里，栈没有诊断价值）。"""
    with _PENDING_LOCK:
        pending = list(_PENDING)
    rss = _rss_bytes() / float(1 << 30)
    if not pending or rss < pending[0] * 0.9:
        return
    try:
        path = os.path.join(directory, f"peak-{os.getpid()}.log")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"ts={time.strftime('%F %T')} pid={os.getpid()} rss={rss:.2f}GiB "
                     f"phase=atexit（未取栈）\nargv={' '.join(sys.argv)[:600]}\n"
                     f"cwd={os.getcwd()}\n")
    except Exception:
        pass


def _mem_available() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _swap_used_pct() -> float | None:
    total = free = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("SwapTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    free = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    if not total or total <= 0 or free is None:
        return None
    return 100.0 * (total - free) / total


def _psi_full_avg10() -> float | None:
    try:
        with open("/proc/pressure/memory", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("full"):
                    for part in line.split():
                        if part.startswith("avg10="):
                            return float(part.split("=", 1)[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _need_action(avail: int | None, psi: float | None, swap_pct: float | None,
                 free_gb: float, psi_limit: float, swap_limit: float) -> str | None:
    """整机是否已经该让路：返回原因或 None。"""
    if avail is not None and avail < int(free_gb * (1 << 30)):
        return f"free={avail / (1 << 30):.2f}GiB"
    if psi is not None and psi >= psi_limit:
        return f"psi_full_avg10={psi:.1f}%"
    if swap_pct is not None and swap_pct >= swap_limit:
        return f"swap_used={swap_pct:.1f}%"
    return None


def _slice_cgroup(root: str) -> str:
    return os.path.join(root, "jepa.slice")


def _slice_victims(root: str) -> list[tuple[int, int]]:
    """列出 slice 内各进程 cgroup 的 (pid, memory.current)，只读。"""
    sl = _slice_cgroup(root)
    out = []
    try:
        names = os.listdir(sl)
    except OSError:
        return out
    for name in names:
        if not name.startswith("pid-"):
            continue
        try:
            pid = int(name[4:])
        except ValueError:
            continue
        raw = _read_int(os.path.join(sl, name, "memory.current"))
        if raw is not None:
            out.append((pid, raw))
    return out


def _read_int(path: str) -> int | None:
    try:
        with open(path, encoding="ascii") as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def _read_int_list(path: str) -> list[int]:
    try:
        with open(path, encoding="ascii") as fh:
            return [int(x) for x in fh.read().split()]
    except (OSError, ValueError):
        return []


def _choose_victim(victims: list[tuple[int, int]], floor_bytes: int) -> int | None:
    """整机内存见底时牺牲谁：slice 里占用最大的那个，且至少 floor_bytes。"""
    if not victims:
        return None
    pid, used = max(victims, key=lambda item: item[1])
    return pid if used >= floor_bytes else None


def _protect_desktop(root: str) -> None:
    """给 Trae（app.slice）和桌面（session.slice）保底内存：回收时优先动分析。

    ``memory.low`` 是软保护，不阻止 OOM 击杀，但能让内核在压力下先换出我们的
    分析进程，而不是把编辑器/桌面换到卡死。已被其它机制设置过就不覆盖。
    """
    targets = (
        ("app.slice", _env_gb("JEPA_PROTECT_APP_GB", DEFAULT_PROTECT_APP_GB)),
        ("session.slice", _env_gb("JEPA_PROTECT_SESSION_GB", DEFAULT_PROTECT_SESSION_GB)),
    )
    for name, gb in targets:
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        if _read_int(os.path.join(path, "memory.low")):
            continue
        _write(os.path.join(path, "memory.low"), str(int(gb * (1 << 30))))


def _watchdog_loop(directory: str, root: str) -> None:
    """整机吃紧时只牺牲 slice 内最大的本地分析，保住编辑器和桌面。

    触发条件（任一）：可用内存低于 ``JEPA_PANIC_FREE_GB``、内存 PSI full avg10
    超过 ``JEPA_PANIC_PSI``、swap 使用率超过 ``JEPA_PANIC_SWAP_PCT``。
    """
    free_gb = _env_gb("JEPA_PANIC_FREE_GB", DEFAULT_PANIC_FREE_GB)
    psi_limit = _env_gb("JEPA_PANIC_PSI", DEFAULT_PANIC_PSI)
    swap_limit = _env_gb("JEPA_PANIC_SWAP_PCT", DEFAULT_PANIC_SWAP_PCT)
    victim_floor = int(_env_gb("JEPA_PANIC_VICTIM_GB", 1.0) * (1 << 30))
    last_kill = 0.0
    while True:
        time.sleep(2.0)
        reason = _need_action(_mem_available(), _psi_full_avg10(), _swap_used_pct(),
                              free_gb, psi_limit, swap_limit)
        if reason is None:
            continue
        if time.time() - last_kill < 5.0:
            continue
        pid = _choose_victim(_slice_victims(root), victim_floor)
        if pid is None or pid == os.getpid():
            continue
        # 杀之前确认该 pid 仍在这个 cgroup 里，避免 pid 复用误伤无关进程。
        procs = _read_int_list(os.path.join(_slice_cgroup(root), f"pid-{pid}", "cgroup.procs"))
        if pid not in procs:
            continue
        try:
            os.kill(pid, 9)
        except OSError:
            continue
        last_kill = time.time()
        try:
            with open(os.path.join(directory, "pressure.log"), "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%F %T')} {reason} -> killed pid={pid}\n")
        except OSError:
            pass


def _start_watchdog(directory: str) -> None:
    """全局只跑一个看门狗（flock 抢锁），随首个受管进程存活。"""
    import fcntl

    root = _delegated_root()
    if root is None:
        return
    try:
        os.makedirs(directory, exist_ok=True)
        fd = os.open(os.path.join(directory, "watchdog.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, ImportError):
        return
    try:
        _protect_desktop(root)
    except Exception:
        pass
    threading.Thread(target=_watchdog_loop, args=(directory, root), daemon=True,
                     name="jepa-mem-watchdog").start()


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
    mode = "cgroup" if cgroup else (f"as-{as_limit:g}g" if as_limit else "none")
    try:
        _append_launch_log(directory, mode)
        threading.Thread(target=_watch, args=(directory,), daemon=True,
                         name="jepa-mem-guard").start()
        atexit.register(_final_peak, directory)
        _start_watchdog(directory)
    except Exception:
        pass
    if os.environ.get("JEPA_MEM_GUARD_VERBOSE", "").strip() not in {"", "0"}:
        where = cgroup if cgroup else (f"RLIMIT_AS={as_limit:g}GiB" if as_limit else "未生效")
        print(f"[memguard] 单进程={_max_gb():g}GiB 聚合="
              f"{_env_gb('JEPA_TOTAL_MAX_GB', DEFAULT_TOTAL_MAX_GB):g}GiB :: {where} :: "
              f"watch={directory}", file=sys.stderr)


_apply()
