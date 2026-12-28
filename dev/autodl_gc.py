#!/usr/bin/env python3
'AutoDL 实验产物的可审计配额回收：只读盘点、计划、校验后归档/删除。\n\n默认 ``plan`` 不写远端、不删除任何文件。``apply`` 只接受本工具生成的计划，\n并在删除前重新核对大小/mtime、打开文件、近期引用和归档哈希。允许处理的对象：\n\n* 任意实验 run 目录中失败或陈旧的 ``*.pt.tmp``；\n* ``*_repo/experiments`` 下与本机 ``experiments/<同名目录>`` 逐文件大小一致、\n  且没有符号链接/缺失/额外文件的整份镜像快照；\n* 通用 ``lean-math/.lake/{build,packages}`` 与 ``/tmp/torchinductor_root`` 可重建缓存（无进程占用时）；\n* 本机已有同 SHA-256 副本、且不受保护的完整模型 CKPT；\n* 已成功退出、无近期引用、超过保护期的实验 CKPT：先 rsync 到本机归档，\n  远端/本机 SHA-256 一致后才删除远端。\n\n数据集（imagenet/flickr/parquet/图片）、conda、``.venv``、TensorBoard 事件、\n原始 JSON/日志和源码不在自动删除范围内。活跃主机租约期间仍可回收不早于租约开始时间之前、无引用/未打开且不在运行进程路径下的过期 CKPT；\n已验证镜像和无进程的构建缓存也允许维护；``sweep`` 子命令自动启用 ``--allow-active-maintenance --reclaim-all-stale`` 一键回收。唯一权重的本机归档达到容量上限时停止选择新权重，\n绝不删除唯一归档来腾空间。\n\n常用命令：\n    python dev/autodl_gc.py plan --host <profile>\n    python dev/autodl_gc.py plan --host <profile> --data-min-free-gb 8\n    python dev/autodl_gc.py apply --plan .trae/autodl-gc/<plan>.json --yes\n    python dev/autodl_gc.py archive-status\n\n保护：``.trae/autodl-gc/pins.txt`` 每行一个精确远端路径或 fnmatch 模式；\n``--protect`` 可追加同名模式。路径/run 名含 p0h/stage1/init/teacher/anchor/\nheadpca/lib10k/best/resume/keep 的基线默认受保护，除非显式 ``--allow-baseline``。\n'
from __future__ import annotations
import argparse; import datetime as dt; import fcntl; import fnmatch; import hashlib; import json; import os; import re; import shlex; import subprocess; import sys; import time; from pathlib import Path, PurePosixPath; ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from dev import autodl_lease as lease; STATE_DIR = ROOT / '.trae' / 'autodl-gc'; ARCHIVE_DIR = STATE_DIR / 'archive'; DEFAULT_DATA_MIN_FREE_GIB = 8.0; DEFAULT_ROOT_MIN_FREE_GIB = 5.0; DEFAULT_ARCHIVE_CAP_GIB = 100.0; DEFAULT_MIN_AGE_HOURS = 12.0; DEFAULT_TIMEOUT = 240; MIB = 1024 ** 2; GIB = 1024 ** 3; MODEL_SUFFIXES = ('.pt', '.pth', '.ckpt'); TMP_CACHE_ROOTS = ('/tmp/torchinductor_root',); CKPT_TOKEN_RE = re.compile('[A-Za-z0-9_./+-]+\\.(?:pt|pth|ckpt)\\b'); RECENT_LOCAL_DAYS = 2.0; NO_EXIT_MIN_AGE_HOURS = 168.0; NO_EXIT_MIN_AGE_HOURS = 168.0; PS_PATH_RE = re.compile(r"/root/[^\s'\";,()\[\]]+"); PROTECTED_NAME = re.compile('(p0h|stage1|init|teacher|anchor|headpca|lib10k|best|resume|keep)', re.I); NON_MODEL_PARTS = {'features', 'probe', 'probes', 'collected', 'eval', 'cache', 'tensors'}; TEXT_SUFFIXES = {'.md', '.py', '.sh', '.json', '.toml', '.yaml', '.yml'}; REFERENCE_FLAGS = re.compile('--(?:resume|init-from|init_checkpoint|teacher-ckpt|anchor-ckpt|shared-concept-anchor-ckpt|source-ckpt|reader-ckpt|tokenizer-ckpt|eval-ckpt)(?:=|\\s+)([^\\s`\'\\"\\\\]+)'); RECENT_INPUT_LINE = re.compile('(?:^|[\\s])(?:--(?:resume|init-from|init_checkpoint|teacher-ckpt|anchor-ckpt|shared-concept-anchor-ckpt|source-ckpt|reader-ckpt|tokenizer-ckpt|eval-ckpt)(?:=|\\s+)|(?:init|resume|teacher_ckpt|anchor_ckpt|source_ckpt)=)([^\\s`\'\\"\\\\]+)'); INVENTORY_SCRIPT = '\necho \'@@DF\'\ndf -B1 --output=target,size,used,avail / /root/autodl-tmp 2>/dev/null || true\necho \'@@FILES\'\nfind /root/autodl-tmp /root -xdev -type f \\( -name \'*.pt\' -o -name \'*.pth\' -o -name \'*.ckpt\' -o -name \'*.pt.tmp\' \\) -size +1M -printf \'%p\\t%s\\t%T@\\n\' 2>/dev/null\necho \'@@EXIT0\'\nfind /root/autodl-tmp /root -xdev -type f -name \'*.exit\' -size -8k -print0 2>/dev/null | xargs -0 -r grep -Il \'EXIT=0\' 2>/dev/null\necho \'@@EXITFAIL\'\nfind /root/autodl-tmp /root -xdev -type f -name \'*.exit\' -size -8k -print0 2>/dev/null | xargs -0 -r grep -IlE \'EXIT=([1-9]|[1-9][0-9]+)\' 2>/dev/null\necho \'@@OPEN\'\nfind /proc/[0-9]*/fd -lname \'*.pt*\' -printf \'%l\\n\' 2>/dev/null\nfind /proc/[0-9]*/fd -lname \'/tmp/torchinductor_root*\' -printf \'%l\\n\' 2>/dev/null\necho \'@@PS\'\nps -eo pid,args 2>/dev/null | grep -E \'[p]ython|[t]rain_on_AutoDL|[l]ake|[l]ean\' | cut -c1-1500\necho \'@@GPU\'\nnvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true\necho \'@@RECENTREFS\'\nfind /root/autodl-tmp /root -maxdepth 4 -xdev -type f \\( -name \'*.sh\' -o -name \'*.py\' -o -name \'*.meta\' -o -name \'*.json\' -o -name \'*.env\' -o -name \'*.yaml\' -o -name \'*.yml\' -o -name \'*.toml\' \\) -mtime -7 -size -2M -print0 2>/dev/null | xargs -0 -r grep -IhE -- \'(--(resume|init-from|init_checkpoint|teacher-ckpt|anchor-ckpt|shared-concept-anchor-ckpt|source-ckpt|reader-ckpt|tokenizer-ckpt|eval-ckpt)(=|[[:space:]]))((/|\\./|\\.\\./)?[A-Za-z0-9_./+-]+\\.pt|(^|[[:space:]])(init|resume|teacher_ckpt|anchor_ckpt|source_ckpt)=(/)?[A-Za-z0-9_./+-]+\\.pt\' 2>/dev/null\necho \'@@CACHE\'\nfor base in /root/JEPA /root/jepa_*_repo /root/autodl-tmp/*_repo; do\n  [ -d "$base/lean-math/.lake" ] || continue\n  for sub in packages build; do\n    p="$base/lean-math/.lake/$sub"\n    [ -d "$p" ] && du -sx -B1 "$p" 2>/dev/null\n  done\ndone\nfor p in /tmp/torchinductor_root; do [ -d \"$p\" ] && du -sx -B1 \"$p\" 2>/dev/null; done\necho \'@@END\'\n'; MIRROR_SCRIPT = '\nfor root in /root/JEPA/experiments /root/jepa_*_repo/experiments /root/autodl-tmp/*_repo/experiments; do\n  [ -d "$root" ] || continue\n  echo "@@ROOT $root"\n  find "$root" -type l -printf \'L\\t%p\\t0\\n\' 2>/dev/null\n  find "$root" -type f -printf \'F\\t%p\\t%s\\n\' 2>/dev/null\ndone\necho \'@@END\'\n'
class GCError(RuntimeError): pass
def _now_iso() -> str: return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()
def _sha256_remote(ssh: list[str], path: str, timeout: int=DEFAULT_TIMEOUT) -> str:
    proc = subprocess.run(ssh + [f'sha256sum -- {shlex.quote(path)}'], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0: raise GCError(f'远端 sha256 失败: {path}: {(proc.stderr or proc.stdout)[-300:]}')
    value = (proc.stdout or '').split()[0]
    if not re.fullmatch('[0-9a-f]{64}', value): raise GCError(f'无法解析远端 sha256: {path}')
    return value
def normalize_remote_path(path: str) -> str:
    if not path or any((ch in path for ch in '\x00\r\n')): raise GCError('空或非法远端路径')
    if any((ch in path for ch in '*?[')): raise GCError(f'删除路径不得含通配符: {path}')
    if path.rstrip('/') in TMP_CACHE_ROOTS: return path.rstrip('/')
    raw_parts = path.split('/')
    if any((part in {'.', '..'} for part in raw_parts)): raise GCError(f'路径不得包含 . 或 .. 段: {path}')
    p = PurePosixPath(path)
    if not p.is_absolute(): raise GCError(f'远端路径必须是规范化绝对路径: {path}')
    value = str(p)
    if not (value.startswith('/root/') or value == '/root'): raise GCError(f'只允许 /root 下的实验产物: {path}')
    return value
def is_protected_data_path(path: str) -> bool: protected_prefixes = ('/root/autodl-tmp/jepa_autodl/data/', '/root/autodl-tmp/jepa_autodl/hf_home/', '/root/autodl-tmp/autodl-pub/', '/root/autodl-tmp/data/', '/root/autodl-tmp/.autodl/', '/root/.cache/', '/root/.local/', '/root/miniconda3/'); return any((path.startswith(p) for p in protected_prefixes)) or '/.venv/' in path
def is_exact_artifact_path(path: str, *, directory: bool=False) -> bool:
    path = normalize_remote_path(path)
    if path in {'/root', '/root/JEPA', '/root/autodl-tmp', '/root/autodl-tmp/jepa_autodl', '/root/autodl-tmp/jepa_autodl/data', '/root/miniconda3'}: return False
    if is_protected_data_path(path): return False
    if directory: mirror = re.fullmatch('/root/(?:autodl-tmp/)?[^/]+(?:_repo)?/experiments/[^/]+', path); root_mirror = re.fullmatch('/root/[^/]+_repo/experiments/[^/]+', path); cache = re.fullmatch('/root/(?:autodl-tmp/)?[^/]+(?:_repo)?/lean-math/\\.lake/(?:build|packages)', path); return bool(mirror or root_mirror or cache or path in TMP_CACHE_ROOTS)
    return path.endswith(('.pt', '.pth', '.ckpt', '.pt.tmp'))
def _is_model_ckpt(path: str, size: int, min_bytes: int=512 * MIB) -> bool:
    if size < min_bytes or not path.endswith(MODEL_SUFFIXES): return False
    parts = set(PurePosixPath(path).parts); return not bool(parts & NON_MODEL_PARTS)
def _parse_df(text: str) -> dict[str, dict[str, int]]:
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[0] == 'Target': continue
        try:
            def bytes_value(value: str) -> int: return int(value) if re.fullmatch('[0-9]+', value) else int(float(value))
            result[fields[0]] = {'size': bytes_value(fields[1]), 'used': bytes_value(fields[2]), 'avail': bytes_value(fields[3]), 'use': fields[4] if len(fields) > 4 else ''}
        except ValueError: continue
    return result
def parse_inventory(text: str) -> dict:
    sections: dict[str, list[str]] = {}; current = None
    for line in text.splitlines():
        if line.startswith('@@'): current = line[2:]; sections.setdefault(current, []); continue
        if current: sections[current].append(line)
    files = []
    for line in sections.get('FILES', []):
        try: path, size, mtime = line.rsplit('\t', 2); files.append({'path': normalize_remote_path(path), 'size': int(size), 'mtime': float(mtime)})
        except (ValueError, GCError): continue
    caches = []
    for line in sections.get('CACHE', []):
        fields = line.split('\t')
        if len(fields) >= 2:
            try:
                path = normalize_remote_path(fields[1])
                if is_exact_artifact_path(path, directory=True): caches.append({'path': path, 'size': int(fields[0])})
            except (ValueError, GCError): continue
    return {'df': _parse_df('\n'.join(sections.get('DF', []))), 'files': files, 'exit0': [x.strip() for x in sections.get('EXIT0', []) if x.strip()], 'exitfail': [x.strip() for x in sections.get('EXITFAIL', []) if x.strip()], 'open': {re.sub(' \\(deleted\\)$', '', x.strip()) for x in sections.get('OPEN', []) if x.strip()}, 'ps': sections.get('PS', []), 'gpu': sections.get('GPU', []), 'recent_refs': sections.get('RECENTREFS', []), 'caches': caches}
def _run_remote(ssh: list[str], script: str, timeout: int) -> tuple[str, int]:
    try: proc = subprocess.run(ssh + [script], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e: raise GCError(f'远端盘点超时 ({timeout}s)') from e
    if proc.returncode != 0 and '@@END' not in (proc.stdout or ''): raise GCError(f'SSH/远端命令失败: {(proc.stderr or proc.stdout)[-500:]}')
    return (proc.stdout or '', proc.returncode)
def local_size_index() -> dict[int, list[Path]]:
    index: dict[int, list[Path]] = {}
    if not (ROOT / 'experiments').is_dir(): return index
    roots = [ROOT / 'experiments', ROOT / '.trae']
    for base in roots:
        for dp, dns, fns in os.walk(base):
            dns[:] = [d for d in dns if d not in {'.git', '.venv', '__pycache__'}]
            for name in fns:
                p = Path(dp) / name
                try: size = p.stat().st_size
                except OSError: continue
                if size >= 512 * MIB and p.suffix in MODEL_SUFFIXES: index.setdefault(size, []).append(p)
    for paths in index.values(): paths.sort(key=lambda p: (0 if 'autodl-gc/archive' in str(p) else 1, len(str(p))))
    return index
def local_reference_names() -> set[str]:
    names: set[str] = set(); scan_roots = ['scripts', 'dev', 'training', 'model', 'inference', 'evaluation']; files: list[Path] = []
    for name in ('Experiments.md', 'Architecture.md', 'AGENTS.md'):
        p = ROOT / name
        if p.is_file(): files.append(p)
    for name in scan_roots:
        base = ROOT / name
        if base.is_file(): files.append(base)
        elif base.is_dir():
            for dp, dns, fns in os.walk(base):
                dns[:] = [d for d in dns if d not in {'__pycache__', '.venv'}]
                for fn in fns:
                    p = Path(dp) / fn
                    if p.suffix in TEXT_SUFFIXES and p.stat().st_size <= 2 * MIB: files.append(p)
    for p in files:
        try: text = p.read_text(encoding='utf-8', errors='replace')
        except OSError: continue
        for match in REFERENCE_FLAGS.finditer(text):
            token = match.group(1).strip('\'"')
            if '.pt' in token: names.add(PurePosixPath(token.replace('\\', '/')).name)
    names |= recent_experiment_ckpt_names(); return names
def load_pins(extra: list[str] | None=None) -> list[str]:
    patterns = list(extra or []); path = STATE_DIR / 'pins.txt'
    if path.is_file(): patterns.extend((line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip() and (not line.lstrip().startswith('#'))))
    return patterns
def is_pinned(path: str, patterns: list[str]) -> bool: return any((fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(PurePosixPath(path).name, pat) for pat in patterns))
def _exit_stem(path: str) -> str: name = PurePosixPath(path).name; return name[:-5] if name.endswith('.exit') else name
def _filesystem_for(path: str, df: dict[str, dict[str, int]]) -> str:
    if path.startswith('/root/autodl-tmp/') and '/root/autodl-tmp' in df: return '/root/autodl-tmp'
    return '/'
def _new_item(category: str, action: str, path: str, size: int, reason: str, fs: str, **extra) -> dict: item = {'id': hashlib.sha256(f'{category}:{path}'.encode()).hexdigest()[:16], 'category': category, 'action': action, 'path': path, 'bytes': size, 'reason': reason, 'fs': fs}; item.update(extra); return item
PS_PREFIX_DENY = {'/root', '/root/autodl-tmp', '/root/JEPA', '/root/miniconda3'}

def _ps_path_prefixes(ps_text: str) -> list[str]:
    raw = [m.group(0).rstrip('/') for m in PS_PATH_RE.finditer(ps_text or '')]
    raw = [p for p in raw if len(p) > 5 and p not in PS_PREFIX_DENY]
    keep = [p for p in raw if not any((q != p and q.startswith(p + '/') for q in raw))]
    out: list[str] = []
    for p in keep:
        if p not in out: out.append(p)
    return out

def _under_ps_prefix(path: str, prefixes: list[str]) -> bool:
    return any(path == p or path.startswith(p + '/') for p in prefixes)

def _active_lease_started_ts(leases, host: str) -> float | None:
    ts: list[float] = []
    for x in leases or []:
        try:
            if x.get('host') == host and lease.lease_state(x, lease._now()) == lease.ACTIVE:
                started = lease._parse_ts(x.get('started_at'))
                if started is not None: ts.append(started.timestamp())
        except Exception: continue
    return min(ts) if ts else None

def recent_experiment_ckpt_names(days: float = RECENT_LOCAL_DAYS) -> set[str]:
    names: set[str] = set(); base = ROOT / 'experiments'
    if not base.is_dir(): return names
    cutoff = time.time() - days * 86400.0
    for entry in os.scandir(base):
        try:
            if not entry.is_dir() or entry.stat().st_mtime < cutoff: continue
        except OSError: continue
        for dp, dns, fns in os.walk(entry.path):
            dns[:] = [d for d in dns if d not in {'raw', 'assets', '__pycache__', '.git'}]
            for fn in fns:
                fp = Path(dp) / fn
                if fp.suffix not in {'.sh', '.py', '.json', '.yaml', '.yml', '.toml'}: continue
                try:
                    st = fp.stat()
                    if st.st_size > 2 * MIB or st.st_mtime < cutoff: continue
                    text = fp.read_text(encoding='utf-8', errors='replace')
                except OSError: continue
                for m in CKPT_TOKEN_RE.finditer(text): names.add(PurePosixPath(m.group(0).replace('\\', '/')).name)
    return names

def _ckpt_block_reason(path: str, name: str, mtime: float, inv: dict, ps_prefixes: list[str], active_started: float | None, gpu_busy: bool, min_age: float, pins: list[str], recent_refs: set[str], local_refs: set[str], allow_baseline: bool, now: float) -> str | None:
    if is_protected_data_path(path): return 'dataset_or_protected_tree'
    ps_text = '\n'.join(inv.get('ps', []))
    if path in inv.get('open', set()) or name in ps_text or path in ps_text or _under_ps_prefix(path, ps_prefixes): return 'open_or_running'
    if now - mtime < min_age: return 'inside_min_age'
    if is_pinned(path, pins): return 'pinned'
    if name in recent_refs or name in local_refs: return 'recent_or_production_reference'
    if not allow_baseline and PROTECTED_NAME.search(name): return 'protected_baseline_name'
    if active_started is not None and mtime >= active_started - 60.0: return 'created_during_active_lease'
    if gpu_busy and active_started is None and now - mtime < max(min_age, 24 * 3600.0): return 'gpu_compute_recent'
    return None

def make_plan(host: str, prof: dict, args, reg) -> dict:
    ssh = lease._ssh_prefix(prof); text, _ = _run_remote(ssh, INVENTORY_SCRIPT, args.timeout); inv = parse_inventory(text); now = time.time(); min_age = args.min_age_hours * 3600; pins = load_pins(args.protect); local_refs = local_reference_names(); recent_refs = set()
    for line in inv['recent_refs']:
        for match in RECENT_INPUT_LINE.finditer(line):
            token = match.group(1).strip('\'"')
            if '.pt' in token: recent_refs.add(PurePosixPath(token.replace('\\', '/')).name)
    success = {_exit_stem(x) for x in inv['exit0']}; failed = {_exit_stem(x) for x in inv['exitfail']}; ps_text = '\n'.join(inv['ps']); ps_prefixes = _ps_path_prefixes(ps_text); gpu_busy = any((line.strip() for line in inv.get('gpu', []))); active_lease = any((x.get('host') == host and lease.lease_state(x, lease._now()) == lease.ACTIVE for x in reg.data.get('leases', []))); active_started = _active_lease_started_ts(reg.data.get('leases', []), host); items: list[dict] = []; blocked = []
    for f in inv['files']:
        path = f['path']
        if not path.endswith('.pt.tmp') or is_protected_data_path(path): continue
        stem = PurePosixPath(path).name[:-len('.pt.tmp')]; opened = path in inv['open']; in_ps = stem in ps_text or path in ps_text; failed_recent = stem in failed and (not opened) and (not in_ps); stale = now - f['mtime'] >= max(24 * 3600, min_age) and (not opened) and (not in_ps)
        if failed_recent or stale: why = 'failed_exit' if failed_recent else 'stale_and_idle'; items.append(_new_item('failed_tmp' if failed_recent else 'stale_tmp', 'delete', path, f['size'], why, _filesystem_for(path, inv['df']), mtime=f['mtime']))
        else: blocked.append({'path': path, 'reason': 'open_or_active_or_no_failed_exit'})
    lean_busy = bool(re.search('(?:^|/)(?:lake|lean)(?:\\s|$)', ps_text, re.M))
    for cache in inv['caches']:
        if (active_lease or gpu_busy) and (not getattr(args, 'allow_active_maintenance', False)): blocked.append({'path': cache['path'], 'reason': 'active_lease_or_gpu_compute'}); continue
        if any((o == cache['path'] or o.startswith(cache['path'].rstrip('/') + '/') for o in inv['open'])): blocked.append({'path': cache['path'], 'reason': 'open_files'}); continue
        if lean_busy and 'lean-math' in cache['path']: blocked.append({'path': cache['path'], 'reason': 'lean_or_lake_process'}); continue
        items.append(_new_item('rebuildable_cache', 'delete', cache['path'], cache['size'], 'lean_build_or_package_cache_idle', _filesystem_for(cache['path'], inv['df']), directory=True))
    size_index = local_size_index()
    for f in inv['files']:
        path, size = (f['path'], f['size'])
        if not _is_model_ckpt(path, size, args.ckpt_min_bytes): continue
        name = PurePosixPath(path).name; stem = name[:-3] if name.endswith('.pt') else PurePosixPath(path).stem; fs = _filesystem_for(path, inv['df']); reason = None
        reason = _ckpt_block_reason(path, name, f['mtime'], inv, ps_prefixes, active_started, gpu_busy, min_age, pins, recent_refs, local_refs, args.allow_baseline, now)
        if reason: blocked.append({'path': path, 'reason': reason}); continue
        locals_same_size = size_index.get(size, []); duplicate = None
        if locals_same_size and (not args.no_duplicate_detection):
            remote_sha = _sha256_remote(ssh, path)
            for local in locals_same_size[:4]:
                try:
                    if _sha256_file(local) == remote_sha: duplicate = local; break
                except OSError: continue
            if duplicate: items.append(_new_item('duplicate_ckpt', 'delete', path, size, 'sha256_matches_local_copy', fs, sha256=remote_sha, local_copy=str(duplicate), mtime=f['mtime'])); continue
        if stem not in success:
            if getattr(args, 'allow_no_exit_metadata', False) and (now - f['mtime'] >= max(min_age, NO_EXIT_MIN_AGE_HOURS * 3600.0)):
                items.append(_new_item('unique_ckpt', 'archive_delete', path, size, 'aged_unreferenced_without_exit_metadata', fs, mtime=f['mtime'], priority=1 if 'preflight' in name.lower() else 0)); continue
            blocked.append({'path': path, 'reason': 'no_successful_exit_metadata'}); continue
        items.append(_new_item('unique_ckpt', 'archive_delete', path, size, 'successful_experiment_unreferenced', fs, mtime=f['mtime'], priority=1 if 'preflight' in name.lower() else 0))
    mirror_stats = _mirror_plan(ssh, args.timeout, ps_text, block_reason='active_lease_or_gpu_compute' if (active_lease or gpu_busy) and (not getattr(args, 'allow_active_maintenance', False)) else ''); items.extend(mirror_stats['items']); blocked.extend(mirror_stats['blocked']); reclaim_all = bool(getattr(args, 'reclaim_all_stale', False)); targets = {'/root/autodl-tmp': int(args.data_min_free_gib * GIB), '/': int(args.root_min_free_gib * GIB)}; rank = {'failed_tmp': 0, 'stale_tmp': 0, 'verified_mirror': 1, 'verified_mirror_batch': 1, 'duplicate_ckpt': 2, 'rebuildable_cache': 3, 'unique_ckpt': 4}; selected = []; selected_paths = set()
    for fs, target in targets.items():
        avail = inv['df'].get(fs, {}).get('avail')
        if avail is None: continue
        deficit = max(0, target - avail); freed = 0; candidates = [x for x in items if x['fs'] == fs]; candidates.sort(key=lambda x: (rank.get(x['category'], 9), -x.get('priority', 0), x.get('mtime', 0), x['path']))
        for item in candidates:
            if (not reclaim_all) and freed >= deficit: blocked.append({'path': item['path'], 'reason': 'quota_already_satisfied'}); continue
            if (not reclaim_all) and item['category'] == 'verified_mirror_batch' and freed + item['bytes'] > deficit:
                need = deficit - freed; tops = list(item.get('tops', [])); sizes = item.get('top_sizes', {}); tops.sort(key=lambda top: (sizes.get(top, 0), top)); chosen, chosen_bytes = ([], 0)
                for top in tops:
                    if chosen_bytes >= need: break
                    chosen.append(top); chosen_bytes += sizes.get(top, 0)
                if chosen:
                    import copy; part = copy.deepcopy(item); part['tops'] = chosen; part['bytes'] = chosen_bytes; part['file_count'] = sum((item.get('top_file_counts', {}).get(top, 0) for top in chosen)); part['partial'] = len(chosen) < len(tops); selected.append(part); selected_paths.add(part['path']); freed += chosen_bytes; remaining = [top for top in tops if top not in set(chosen)]
                    if remaining: blocked.append({'path': item['path'], 'reason': f'quota_left_unselected_tops={len(remaining)}'})
                    continue
            selected.append(item); selected_paths.add(item['path']); freed += item['bytes']
        if (not reclaim_all) and freed < deficit: blocked.append({'path': f'{fs}:quota', 'reason': f'insufficient_eligible_bytes={deficit - freed}'})
    dedup = {}
    for item in selected: dedup[item['path']] = item
    selected = sorted(dedup.values(), key=lambda x: (x['fs'], x['category'], x['path'])); archive_bytes = sum((x['bytes'] for x in selected if x['action'] == 'archive_delete')); cap_bytes = int(args.archive_cap_gib * GIB); used_archive = _archive_usage()
    if used_archive + archive_bytes > cap_bytes:
        kept = []
        for item in selected:
            if item['action'] == 'archive_delete' and used_archive + archive_bytes > cap_bytes: archive_bytes -= item['bytes']; blocked.append({'path': item['path'], 'reason': 'local_archive_capacity'})
            else: kept.append(item)
        selected = kept
    plan = {'version': 1, 'created_at': _now_iso(), 'host': host, 'data_min_free_gib': args.data_min_free_gib, 'root_min_free_gib': args.root_min_free_gib, 'archive_cap_gib': args.archive_cap_gib, 'allow_active_maintenance': bool(getattr(args, 'allow_active_maintenance', False)), 'active_host_lease': active_lease, 'df_before': inv['df'], 'items': selected, 'blocked': blocked, 'summary': {'selected_bytes': sum((x['bytes'] for x in selected)), 'archive_bytes': archive_bytes, 'selected_count': len(selected), 'blocked_count': len(blocked), 'archive_used_bytes': used_archive}}; return plan
def _parse_mirror_text(text: str) -> dict[str, list[dict]]:
    roots: dict[str, list[dict]] = {}; root = None
    for line in text.splitlines():
        if line.startswith('@@ROOT '): root = line[len('@@ROOT '):].strip(); roots.setdefault(root, []); current_root = root; continue
        if line == '@@END': break
        if root and line:
            parts = line.split('\t')
            if len(parts) >= 3: kind, path, size = (parts[0], parts[1], parts[2]); roots[root].append({'kind': kind, 'path': path, 'size': int(size or 0)})
    return roots
def _is_mirror_cache_rel(rel: str) -> bool: parts = PurePosixPath(rel).parts; return '__pycache__' in parts or rel.endswith(('.pyc', '.pyo', '.DS_Store'))
def _mirror_fingerprint(entries: list[dict], root: str, top: str | None=None) -> str:
    rows = []; prefix = root.rstrip('/') + '/'
    for e in entries:
        path = e['path']
        if not path.startswith(prefix): continue
        rel = path[len(prefix):]
        if top is not None and rel.split('/', 1)[0] != top: continue
        rows.append(f"{e['kind']}\t{rel}\t{e['size']}")
    rows.sort(); return hashlib.sha256('\n'.join(rows).encode()).hexdigest()
def _mirror_plan(ssh: list[str], timeout: int, ps_text: str='', block_reason: str='') -> dict:
    try: text, _ = _run_remote(ssh, MIRROR_SCRIPT, timeout)
    except GCError as e: return {'items': [], 'blocked': [{'path': '*_repo/experiments', 'reason': str(e)}]}
    roots = _parse_mirror_text(text); items, blocked = ([], [])
    for root, entries in roots.items():
        groups: dict[str, dict] = {}
        for e in entries:
            prefix = root.rstrip('/') + '/'
            if not e['path'].startswith(prefix): continue
            rel = e['path'][len(prefix):]
            if '/' not in rel: continue
            top, sub = rel.split('/', 1)
            if _is_mirror_cache_rel(rel): continue
            g = groups.setdefault(top, {'files': 0, 'bytes': 0, 'bad': 0, 'entries': []}); g['entries'].append(e); local = ROOT / 'experiments' / rel
            if e['kind'] != 'F': g['bad'] += 1; continue
            g['files'] += 1; g['bytes'] += e['size']
            try:
                if not local.is_file() or local.stat().st_size != e['size']: g['bad'] += 1
            except OSError: g['bad'] += 1
        good_tops = []; good_entries = []; total_bytes = 0
        for top, g in groups.items():
            path = f"{root.rstrip('/')}/{top}"
            if not is_exact_artifact_path(path, directory=True): blocked.append({'path': path, 'reason': 'path_fence'})
            elif g['files'] > 0 and g['bad'] == 0: good_tops.append(top); good_entries.extend(g['entries']); total_bytes += g['bytes']
            else: blocked.append({'path': path, 'reason': f"unmatched_or_symlink_files={g['bad']}"})
        if good_tops:
            repo = PurePosixPath(root).parent
            if block_reason: blocked.append({'path': root, 'reason': block_reason})
            elif str(repo) in ps_text: blocked.append({'path': root, 'reason': 'repository_in_active_process'})
            else: items.append(_new_item('verified_mirror_batch', 'delete', root, total_bytes, 'all_listed_experiment_dirs_match_local_sizes', '/root/autodl-tmp' if root.startswith('/root/autodl-tmp/') else '/', directory=True, root=root, tops=sorted(good_tops), file_count=len(good_entries), top_sizes={top: groups[top]['bytes'] for top in good_tops}, top_file_counts={top: groups[top]['files'] for top in good_tops}, fingerprint=hashlib.sha256('\n'.join(sorted(good_tops)).encode()).hexdigest()))
    return {'items': items, 'blocked': blocked}
def _archive_usage() -> int:
    total = 0
    if not ARCHIVE_DIR.is_dir(): return 0
    for dp, _dns, fns in os.walk(ARCHIVE_DIR):
        for fn in fns:
            if fn.endswith('.gc.json'): continue
            try: total += (Path(dp) / fn).stat().st_size
            except OSError: pass
    return total
def print_plan(plan: dict) -> None:
    s = plan['summary']; print(f"主机 {plan['host']}  active_lease={plan['active_host_lease']}")
    for fs, df in plan['df_before'].items(): print(f"  {fs}: avail={df['avail'] / GIB:.2f} GiB used={df['used'] / GIB:.2f} GiB")
    print(f"计划 {s['selected_count']} 项，释放 {s['selected_bytes'] / GIB:.2f} GiB；需归档 {s['archive_bytes'] / GIB:.2f} GiB；跳过/保护 {s['blocked_count']} 项"); counts: dict[str, list[int]] = {}
    for item in plan['items']: c = counts.setdefault(item['category'], [0, 0]); c[0] += 1; c[1] += item['bytes']
    for category, (n, size) in sorted(counts.items()): print(f'  {category:18s} {n:4d} 项 {size / GIB:8.2f} GiB')
    for item in sorted(plan['items'], key=lambda x: -x['bytes'])[:30]: print(f"  [{item['action']:13s}] {item['bytes'] / GIB:7.2f}G  {item['path']}")
    if len(plan['items']) > 30: print(f"  ... 其余 {len(plan['items']) - 30} 项见 JSON")
    if plan.get('blocked'):
        from collections import Counter
        bc = Counter(str(b.get('reason', '')).split('=')[0] for b in plan['blocked'])
        print('  跳过/保护原因：' + ', '.join(f'{k}:{v}' for k, v in bc.most_common(10)))
def save_plan(plan: dict) -> Path: out_dir = STATE_DIR / 'plans'; out_dir.mkdir(parents=True, exist_ok=True); stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S'); path = out_dir / f"{stamp}_{plan['host']}.json"; path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8'); latest = out_dir / f"latest_{plan['host']}.json"; latest.write_text(path.read_text(encoding='utf-8'), encoding='utf-8'); return path
def _remote_stat(ssh: list[str], path: str) -> tuple[int, float]:
    cmd = f"stat -c '%s %Y' -- {shlex.quote(path)}"; proc = subprocess.run(ssh + [cmd], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0: raise GCError(f'路径已不存在或无法 stat: {path}')
    size, epoch = (proc.stdout or '').split()[:2]; return (int(size), float(epoch))
def _ssh_retry(ssh: list[str], command: str, *, timeout: int=180, attempts: int=3):
    last = None
    for attempt in range(attempts):
        proc = subprocess.run(ssh + [command], capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0: return proc
        last = proc; combined = (proc.stderr or proc.stdout or '').lower(); transient = any((s in combined for s in ('temporary failure in name resolution', 'connection reset', 'connection timed out', 'connection closed', 'broken pipe')))
        if not transient or attempt + 1 >= attempts: break
        time.sleep(2 * (attempt + 1))
    return last
def _remove_remote(ssh: list[str], path: str, directory: bool) -> None:
    if not is_exact_artifact_path(path, directory=directory): raise GCError(f'删除路径未通过安全闸门: {path}')
    cmd = ('rm -rf -- ' if directory else 'rm -f -- ') + shlex.quote(path); proc = _ssh_retry(ssh, cmd, timeout=180)
    if proc.returncode != 0: raise GCError(f'删除失败: {path}: {(proc.stderr or proc.stdout)[-300:]}')
def _remove_mirror_tops(ssh: list[str], root: str, tops: list[str]) -> None:
    paths = []
    for top in tops:
        if not top or '/' in top or top in {'.', '..'}: raise GCError(f'非法镜像顶层目录: {top!r}')
        path = f"{root.rstrip('/')}/{top}"
        if not is_exact_artifact_path(path, directory=True): raise GCError(f'镜像路径未通过安全闸门: {path}')
        paths.append(path)
    script = '\nset -eu\nroot=$1\ncount=0\nwhile IFS= read -r -d \'\' p; do\n  case "$p" in\n    "$root"/*) ;;\n    *) echo "unsafe path: $p" >&2; exit 90 ;;\n  esac\n  rel=${p#"$root"/}\n  case "$rel" in\n    */*|""|.|..) echo "not direct child: $p" >&2; exit 91 ;;\n  esac\n  rm -rf -- "$p"\n  count=$((count + 1))\ndone\necho "removed=$count"\n'; command = 'bash -c ' + shlex.quote(script) + ' gc-mirror-batch ' + shlex.quote(root); last = None
    for attempt in range(3):
        proc = subprocess.run(ssh + [command], input='\x00'.join(paths) + '\x00', capture_output=True, text=True, timeout=1800)
        if proc.returncode == 0: return
        last = proc; combined = (proc.stderr or proc.stdout or '').lower(); transient = any((s in combined for s in ('temporary failure in name resolution', 'connection reset', 'connection timed out', 'connection closed', 'broken pipe')))
        if not transient or attempt == 2: break
        time.sleep(2 * (attempt + 1))
    raise GCError(f'批量镜像删除失败: {(last.stderr or last.stdout)[-500:]}')
def _archive_remote_file(ssh: list[str], prof: dict, host: str, item: dict) -> Path:
    path = item['path']; remote_sha = item.get('sha256') or _sha256_remote(ssh, path); local = ARCHIVE_DIR / 'files' / host / path.lstrip('/')
    if local.exists() and _sha256_file(local) != remote_sha: local = local.with_name(local.name + f'.{remote_sha[:12]}')
    local.parent.mkdir(parents=True, exist_ok=True); remote_spec = f"{prof.get('user') or 'root'}@{prof.get('host')}:{path}"; ssh_e = ' '.join((shlex.quote(x) for x in ssh[:-1])); cmd = ['rsync', '-a', '--partial', '--timeout=180', '-e', ssh_e, remote_spec, str(local)]; proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0: raise GCError(f'rsync 失败: {path}: {(proc.stderr or proc.stdout)[-500:]}')
    local_sha = _sha256_file(local)
    if remote_sha != local_sha: raise GCError(f'归档 SHA-256 不一致，保留远端: {path}')
    post_sha = _sha256_remote(ssh, path)
    if post_sha != remote_sha: raise GCError(f'远端文件在归档期间发生变化，保留远端: {path}')
    sidecar = local.with_name(local.name + '.gc.json'); sidecar.write_text(json.dumps({'host': host, 'remote_path': path, 'size': item['bytes'], 'sha256': remote_sha, 'archived_at': _now_iso(), 'plan_id': item['id'], 'reason': item['reason']}, ensure_ascii=False, indent=2), encoding='utf-8'); return local
def apply_plan(plan_path: Path, reg, args) -> int:
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan.get('version') != 1: raise GCError('不支持的计划版本')
    if not args.yes: raise GCError('apply 必须显式加 --yes；先检查计划中的精确路径')
    host = plan['host']; STATE_DIR.mkdir(parents=True, exist_ok=True); lock_fh = (STATE_DIR / f'{host}.apply.lock').open('a+', encoding='utf-8')
    try: fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e: lock_fh.close(); raise GCError(f'{host} 已有另一个 autodl_gc apply 在运行') from e
    try: return _apply_plan_locked(plan_path, plan, args, host)
    finally: fcntl.flock(lock_fh, fcntl.LOCK_UN); lock_fh.close()
def _apply_plan_locked(plan_path: Path, plan: dict, args, host: str) -> int:
    host, prof = lease._profile_or_exit(args.env, host); ssh = lease._ssh_prefix(prof); inv_text, _ = _run_remote(ssh, INVENTORY_SCRIPT, args.timeout); inv = parse_inventory(inv_text); registry_path = Path(args.registry); current_reg = json.loads(registry_path.read_text(encoding='utf-8')) if registry_path.is_file() else {'leases': []}; active_lease = any((x.get('host') == host and lease.lease_state(x, lease._now()) == lease.ACTIVE for x in current_reg.get('leases', []))); active_started = _active_lease_started_ts(current_reg.get('leases', []), host); ps_text = '\n'.join(inv['ps']); ps_prefixes = _ps_path_prefixes(ps_text); gpu_busy = any((line.strip() for line in inv.get('gpu', []))); current_refs = set(); local_refs = local_reference_names()
    for line in inv['recent_refs']:
        for match in RECENT_INPUT_LINE.finditer(line):
            token = match.group(1).strip('\'"')
            if '.pt' in token: current_refs.add(PurePosixPath(token.replace('\\', '/')).name)
    errors, deleted = ([], [])
    for item in plan['items']:
        path = item['path']
        try:
            directory = bool(item.get('directory'))
            if item['category'] == 'verified_mirror_batch':
                if not re.fullmatch('/root/(?:autodl-tmp/)?[^/]+(?:_repo)?/experiments', path): raise GCError('镜像批次根路径不合法')
            elif not is_exact_artifact_path(path, directory=directory): raise GCError('路径安全校验失败')
            if item['category'] == 'verified_mirror_batch':
                if (active_lease or gpu_busy) and (not getattr(args, 'allow_active_maintenance', False)) and (not plan.get('allow_active_maintenance', False)): raise GCError('计划生成后主机出现活跃租约或 GPU 计算')
                if str(PurePosixPath(item['root']).parent) in ps_text: raise GCError('代码树出现在新进程命令中')
                fresh_text, _ = _run_remote(ssh, MIRROR_SCRIPT, args.timeout); fresh_roots = _parse_mirror_text(fresh_text); fresh_entries = fresh_roots.get(item['root'])
                if fresh_entries is None: raise GCError('镜像根已消失')
                selected_tops = set(item['tops']); fresh_tops = {e['path'][len(item['root'].rstrip('/') + '/'):].split('/', 1)[0] for e in fresh_entries if e['path'].startswith(item['root'].rstrip('/') + '/') and '/' in e['path'][len(item['root'].rstrip('/') + '/'):]}
                if selected_tops & fresh_tops != selected_tops: raise GCError('部分待删镜像目录已消失')
                for top in selected_tops:
                    prefix = item['root'].rstrip('/') + '/' + top + '/'; own = []
                    for e in fresh_entries:
                        if not e['path'].startswith(prefix): continue
                        rel = e['path'][len(item['root'].rstrip('/') + '/'):]
                        if not _is_mirror_cache_rel(rel): own.append((e, rel))
                    if not own or any((e['kind'] != 'F' for e, _ in own)): raise GCError(f'镜像目录出现符号链接或为空: {top}')
                    for e, rel in own:
                        local = ROOT / 'experiments' / rel
                        if not local.is_file() or local.stat().st_size != e['size']: raise GCError(f'镜像发生变化或本机不再匹配: {top}')
                _remove_mirror_tops(ssh, item['root'], sorted(selected_tops)); deleted.append(item); print(f"DELETED {item['bytes'] / GIB:.2f}G {path} ({len(selected_tops)} verified experiment dirs)", flush=True); continue
            elif item['category'] == 'rebuildable_cache':
                if (active_lease or gpu_busy) and (not getattr(args, 'allow_active_maintenance', False)) and (not plan.get('allow_active_maintenance', False)): raise GCError('计划生成后主机出现活跃租约或 GPU 计算')
                if 'lean-math' in path and re.search('(?:^|/)(?:lake|lean)(?:\\s|$)', '\n'.join(inv['ps']), re.M): raise GCError('Lean/Lake 正在运行')
                if any((o == path or o.startswith(path.rstrip('/') + '/') for o in inv['open'])): raise GCError('缓存目录仍被打开')
            else:
                size, mtime = _remote_stat(ssh, path)
                if size != item['bytes']: raise GCError(f"大小已变化: {size} != {item['bytes']}")
                if abs(mtime - item.get('mtime', mtime)) > 2: raise GCError('mtime 已变化，拒绝删除')
                name = PurePosixPath(path).name
                if path in inv['open'] or name in ps_text or path in ps_text or _under_ps_prefix(path, ps_prefixes): raise GCError('文件已被打开或出现在新进程命令中')
                if item['category'] in {'duplicate_ckpt', 'unique_ckpt'}:
                    if active_started is not None and mtime >= active_started - 60.0: raise GCError('文件不早于活跃租约开始时间')
                    if name in current_refs or name in local_refs: raise GCError('计划生成后出现输入引用或生产代码引用')
                    if is_pinned(path, load_pins()): raise GCError('路径现已 pin')
                if item['category'] == 'duplicate_ckpt':
                    sha = _sha256_remote(ssh, path)
                    if sha != item['sha256']: raise GCError('远端 SHA-256 与计划不一致')
                elif item['action'] == 'archive_delete':
                    if _archive_usage() + size > int(plan['archive_cap_gib'] * GIB): raise GCError('本机归档容量不足')
                    _archive_remote_file(ssh, prof, host, item)
            _remove_remote(ssh, path, directory); deleted.append(item); print(f"DELETED {item['bytes'] / GIB:.2f}G {path}", flush=True)
        except Exception as e: errors.append({'id': item['id'], 'path': path, 'error': str(e)}); print(f'SKIP {path}: {e}', flush=True)
    audit_path = STATE_DIR / 'audit.jsonl'
    with audit_path.open('a', encoding='utf-8') as f: f.write(json.dumps({'at': _now_iso(), 'host': host, 'plan': str(plan_path), 'deleted': deleted, 'errors': errors}, ensure_ascii=False) + '\n')
    plan['applied_at'] = _now_iso(); plan['apply_errors'] = errors; plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8'); print(f"完成：删除 {len(deleted)} 项 / {sum((x['bytes'] for x in deleted)) / GIB:.2f} GiB，失败/跳过 {len(errors)} 项。审计：{audit_path}"); df_text, _ = _run_remote(ssh, 'df -B1 --output=target,size,used,avail / /root/autodl-tmp', 60)
    for line in df_text.splitlines(): print(line)
    return 1 if errors else 0
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('--env', default=str(ROOT / '.env.autodl'), help='AutoDL profile 文件'); p.add_argument('--registry', default=str(ROOT / '.trae/autodl/registry.json'), help='租约 registry'); sub = p.add_subparsers(dest='command', required=True)
    def add_common(sp): sp.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT); sp.add_argument('--data-min-free-gib', type=float, default=DEFAULT_DATA_MIN_FREE_GIB); sp.add_argument('--root-min-free-gib', type=float, default=DEFAULT_ROOT_MIN_FREE_GIB); sp.add_argument('--archive-cap-gib', type=float, default=DEFAULT_ARCHIVE_CAP_GIB); sp.add_argument('--min-age-hours', type=float, default=DEFAULT_MIN_AGE_HOURS); sp.add_argument('--ckpt-min-bytes', type=int, default=512 * MIB); sp.add_argument('--protect', action='append', default=[], help='额外保护路径/fnmatch'); sp.add_argument('--allow-baseline', action='store_true', help='允许回收基线名称权重'); sp.add_argument('--allow-active-maintenance', action='store_true', help='活跃租约期间也允许已验证镜像/空闲构建缓存；不解除 CKPT 保护'); sp.add_argument('--no-duplicate-detection', action='store_true'); sp.add_argument('--reclaim-all-stale', action='store_true', help='不按配额截断：选择所有可安全回收的过期产物（仍受归档容量与保护规则限制）'); sp.add_argument('--allow-no-exit-metadata', action='store_true', help='允许归档回收缺少成功退出元数据但超过 7 天且无引用/未运行的 CKPT（仍先归档并校验 SHA-256）')
    pp = sub.add_parser('plan', help='只读盘点并保存计划（不删除）'); pp.add_argument('--host', required=True); pp.add_argument('--json', action='store_true', help='输出完整 JSON'); add_common(pp); pp.set_defaults(func='plan'); ap = sub.add_parser('apply', help='执行已保存计划；每项删除前重新核验'); ap.add_argument('--plan', required=True); ap.add_argument('--yes', action='store_true'); ap.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT); ap.add_argument('--env', default=p.get_default('env')); ap.add_argument('--registry', default=p.get_default('registry')); ap.set_defaults(func='apply'); st = sub.add_parser('archive-status', help='查看本机归档逻辑占用与容量'); st.add_argument('--archive-cap-gib', type=float, default=DEFAULT_ARCHIVE_CAP_GIB); st.set_defaults(func='status'); sw = sub.add_parser('sweep', help='一键回收：plan（自动 --allow-active-maintenance --reclaim-all-stale）+ 可选 --yes apply'); sw.add_argument('--host', required=True); sw.add_argument('--yes', action='store_true'); add_common(sw); sw.set_defaults(func='sweep', ckpt_min_bytes=256 * MIB); return p
def main(argv: list[str] | None=None) -> int:
    args = build_parser().parse_args(argv)
    if args.func == 'status': used = _archive_usage(); print(f'archive={ARCHIVE_DIR}'); print(f'used={used / GIB:.2f} GiB cap={args.archive_cap_gib:.2f} GiB'); return 0
    if args.func == 'apply':
        reg = lease.Registry(Path(args.registry)) if hasattr(lease, 'Registry') else None
        if reg is None: reg = type('R', (), {'data': json.loads(Path(args.registry).read_text())})()
        return apply_plan(Path(args.plan), reg, args)
    if args.func == 'sweep': args.allow_active_maintenance = True; args.reclaim_all_stale = True; args.allow_no_exit_metadata = True
    host, prof = lease._profile_or_exit(args.env, args.host); registry_path = Path(args.registry); data = json.loads(registry_path.read_text(encoding='utf-8')) if registry_path.is_file() else {'leases': []}; reg = type('R', (), {'data': data})(); plan = make_plan(host, prof, args, reg); path = save_plan(plan)
    if getattr(args, 'json', False): print(json.dumps(plan, ensure_ascii=False, indent=2))
    else: print_plan(plan)
    print(f'\n计划已保存：{path}')
    if args.func == 'sweep' and args.yes: return apply_plan(path, reg, args)
    print(f'执行：python dev/autodl_gc.py apply --plan {path} --yes'); return 0
if __name__ == '__main__':
    try: raise SystemExit(main())
    except GCError as e: print(f'[autodl-gc] {e}', file=sys.stderr); raise SystemExit(2)
