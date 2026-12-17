'分配前的内存预算守卫：把失控的大块分配变成可读的 MemoryGuardError。\n\n本机只有 30 GiB 内存，且编辑器的全部 agent 会话与编辑器共享同一台机器：单个\npython 分析进程只要申请到几十 GiB，内核就会做全局 OOM 击杀。运行期护栏由\n``scripts/jepa_mem_guard.py`` 在进程启动时把本进程放进独立 cgroup\n（``memory.high`` 触发换出、``memory.max`` 只在本组内 OOM、``memory.swap.max``\n允许进 swap）；这里负责在被 cgroup 杀掉之前就给出可读的预算判断。\n\n- 预算优先取自身 cgroup 的 ``memory.max - memory.current``；\n- 拿不到 cgroup 时退回 ``min(MemAvailable / 2, DEFAULT_LIMIT_GB)``；\n- ``JEPA_MEM_LIMIT_GB`` 仍是显式覆盖（``off`` 关闭）；\n- 判定式是"待分配 <= 剩余预算"，连续多次中等分配同样会被拦住；\n- 只判断容量，不改变任何统计口径。\n'
from __future__ import annotations
import os; import sys; import time; GiB = float(1 << 30); DEFAULT_LIMIT_GB = 12.0; _OFF = {'off', 'none', 'disable', '0'}
class MemoryGuardError(MemoryError): pass
def _page_size() -> int: return int(os.sysconf('SC_PAGE_SIZE'))
def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding='ascii') as fh: return fh.read().strip()
    except OSError: return None
def _meminfo(field: str) -> int | None:
    try:
        with open('/proc/meminfo', encoding='ascii') as fh:
            for line in fh:
                if line.startswith(field): return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError): return None
    return None
def available_bytes() -> int:
    val = _meminfo('MemAvailable:')
    if val is not None: return val
    try: return int(os.sysconf('SC_AVPHYS_PAGES')) * _page_size()
    except (ValueError, OSError): return 0
def rss_bytes() -> int:
    try:
        with open('/proc/self/statm', encoding='ascii') as fh: return int(fh.read().split()[1]) * _page_size()
    except (OSError, ValueError, IndexError): return 0
def cgroup_limits() -> dict | None:
    rel = None
    try:
        with open('/proc/self/cgroup', encoding='ascii') as fh:
            for line in fh:
                if line.startswith('0::'): rel = line.strip().split('::', 1)[1]; break
    except OSError: return None
    if not rel: return None
    base = '/sys/fs/cgroup' + rel; raw_max = _read_text(os.path.join(base, 'memory.max')); raw_cur = _read_text(os.path.join(base, 'memory.current')); raw_high = _read_text(os.path.join(base, 'memory.high'))
    if raw_max is None or raw_cur is None: return None
    out = {'current': int(raw_cur), 'max': None, 'high': None}
    if raw_max != 'max': out['max'] = int(raw_max)
    if raw_high and raw_high != 'max': out['high'] = int(raw_high)
    return out
def budget_bytes() -> int:
    raw = os.environ.get('JEPA_MEM_LIMIT_GB', '').strip()
    if raw.lower() in _OFF: return 1 << 62
    if raw:
        try: return max(int(float(raw) * GiB) - rss_bytes(), int(GiB))
        except ValueError: pass
    limits = cgroup_limits()
    if limits is not None and limits['max'] is not None: return max(limits['max'] - limits['current'], 0)
    return max(min(int(0.5 * available_bytes()), int(DEFAULT_LIMIT_GB * GiB)), int(GiB))
def guard_bytes(nbytes: int, what: str) -> None:
    need = int(nbytes)
    if need <= 0: return
    budget = budget_bytes()
    if need <= budget: return
    limits = cgroup_limits() or {}; raise MemoryGuardError(f"{what} 需要 {need / GiB:.2f} GiB，超过剩余预算 {budget / GiB:.2f} GiB（cgroup 上限 {_fmt_gib(limits.get('max'))}、已用 {_fmt_gib(limits.get('current'))}、high {_fmt_gib(limits.get('high'))}，进程 RSS {rss_bytes() / GiB:.2f} GiB，系统可用 {available_bytes() / GiB:.2f} GiB）。先按行/列分块，或者把 float64 降到 float32；确需整块内存时显式抬高 JEPA_MEM_MAX_GB。")
def _fmt_gib(value) -> str: return 'n/a' if value is None else f'{value / GiB:.2f} GiB'
def guard_matrix(rows: int, cols: int, itemsize: int=8, what: str='矩阵') -> None: guard_bytes(int(rows) * int(cols) * int(itemsize), what)
HEAVY_SLOT_DIR = '/tmp/jepa-memguard/heavy-slots'; DEFAULT_HEAVY_SLOTS = 2; DEFAULT_SLOT_WAIT_S = 1800.0; _held_slot: int | None = None
def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, '').strip()
    if raw.lower() in _OFF: return 0
    if not raw: return default
    try: return int(float(raw))
    except ValueError: return default
def _slot_holder(path: str) -> str:
    try:
        with open(path, encoding='utf-8', errors='replace') as fh: return fh.read(300).strip() or '?'
    except OSError: return '?'
def acquire_heavy_slot(what: str='重内存任务', *, slots: int | None=None, wait_s: float | None=None) -> bool:
    global _held_slot
    if os.environ.get('JEPA_MEM_GUARD', '').strip().lower() in _OFF: return False
    if _held_slot is not None: return True
    total = _env_int('JEPA_HEAVY_SLOTS', DEFAULT_HEAVY_SLOTS) if slots is None else int(slots)
    if total <= 0: return False
    try: import fcntl
    except ImportError: return False
    wait = DEFAULT_SLOT_WAIT_S if wait_s is None else float(wait_s)
    try: os.makedirs(HEAVY_SLOT_DIR, exist_ok=True)
    except OSError: return False
    deadline = time.monotonic() + max(wait, 0.0); next_note = 0.0
    while True:
        for index in range(total):
            path = os.path.join(HEAVY_SLOT_DIR, f'slot-{index}.lock')
            try: fd = os.open(path, os.O_RDWR | os.O_CREAT, 436)
            except OSError: continue
            try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError: os.close(fd); continue
            info = f"pid={os.getpid()} since={time.strftime('%F %T')} what={what} argv={' '.join(sys.argv)[:200]}\n"
            try: os.ftruncate(fd, 0); os.write(fd, info.encode('utf-8', 'replace'))
            except OSError: pass
            _held_slot = fd; return True
        now = time.monotonic(); holders = ', '.join((_slot_holder(os.path.join(HEAVY_SLOT_DIR, f'slot-{i}.lock')).replace('\n', ' ') for i in range(total)))
        if now >= deadline: raise MemoryGuardError(f'{what} 需要重内存 slot，但 {total} 个 slot 已全部占用超过 {wait:.0f}s：{holders}。等它们结束再跑，或显式抬高 JEPA_HEAVY_SLOTS。')
        if now >= next_note: print(f'[memguard] {what} 排队等待重内存 slot（{total} 个均占用）：{holders}', file=sys.stderr, flush=True); next_note = now + 30.0
        time.sleep(2.0)
