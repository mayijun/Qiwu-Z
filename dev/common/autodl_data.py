'AutoDL 训练数据盘点与实例间传输（autodl_queue 的可复用逻辑）。\n\n优先级：目标机已有 / 公共数据挂载 → 其他实例直传（SSH agent 转发 + rsync）→\n经本机加密流中转 → 显式使用既有公网下载流程。本模块**不会自动从公网下载**，\n也不会搬运 ImageNet 原图等超大数据集；它们优先使用 AutoDL 公共数据或控制台\n「跨实例拷贝数据盘」。\n\n只依赖 autodl_lease 的 SSH 解析与错误工具；所有路径均由调用方显式传入或来自\n通用搜索规则，不绑定某个实验 / run。\n'
from __future__ import annotations
import base64; import concurrent.futures; import fnmatch; import json; import posixpath; import shlex; import subprocess; import sys; from pathlib import Path; from dev import autodl_lease as lease; DATASET_SPECS = {'flickr30k': {'patterns': ('flickr30k_train.parquet', 'flickr30k_val.parquet', 'flickr30k_train_bytes.parquet'), 'required_any': ('flickr30k_train.parquet', 'flickr30k_train_bytes.parquet'), 'dest': '', 'description': 'Flickr30k parquet（image/caption；是否内嵌图片由源文件本身决定）'}, 'coco_captions': {'patterns': ('coco_train.parquet', 'train-*.parquet'), 'required_any': ('coco_train.parquet', 'train-*.parquet'), 'dest': '', 'require_coco_path_for_shards': True, 'description': 'COCO Captions 训练 parquet（coco_train.parquet 或路径含 coco 的 train-*.parquet）'}}; DEFAULT_DATASETS = ('flickr30k', 'coco_captions'); DATA_SEARCH_ROOTS = ('/root/autodl-tmp', '/root/autodl-nas', '/root/autodl-fs', '/root/datasets', '/root/autodl-pub/Flickr30k', '/root/autodl-pub/flickr30k'); FIND_PRUNE_NAMES = ('images', 'ImageNet', 'ILSVRC2012', 'COCO2017', 'train2017', 'val2017')
def _q(value: str) -> str: return shlex.quote(str(value))
def _run_capture(prof, cmd: str, timeout: int):
    try: proc = subprocess.run(lease._ssh_prefix(prof) + [cmd], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return (False, f'timeout>{timeout}s')
    except OSError as exc: return (False, str(exc))
    if proc.returncode != 0: out = ((proc.stdout or '') + (proc.stderr or '')).strip(); return (False, (out or f'ssh rc={proc.returncode}')[-500:])
    return (True, proc.stdout or '')
def _find_remote_cmd(patterns, maxdepth=6) -> str:
    name_expr = ' -o '.join((f'-name {_q(p)}' for p in patterns)); prune_expr = ' -o '.join((f'-name {_q(n)}' for n in FIND_PRUNE_NAMES)); jobs = []
    for root in DATA_SEARCH_ROOTS: jobs.append(f"find {_q(root)} -maxdepth {maxdepth} \\( -type d \\( {prune_expr} \\) -prune \\) -o -type f \\( {name_expr} \\) -printf '%s\\t%p\\n' 2>/dev/null")
    return '; '.join(jobs) + '; true'
def _parse_find(output: str):
    files = {}
    for line in output.splitlines():
        if '\t' not in line: continue
        size_s, _, path = line.partition('\t')
        try: size = int(size_s)
        except ValueError: continue
        if path.startswith('/'): files[path] = {'path': path, 'name': Path(path).name, 'size': size}
    return list(files.values())
def inventory(prof, patterns, timeout=45): ok, out = _run_capture(prof, _find_remote_cmd(patterns), timeout); return _parse_find(out) if ok else None
def _matches(files, pattern): return [f for f in files if fnmatch.fnmatch(f['name'], pattern)]
def _matches_dataset(spec, files):
    out = []
    for pattern in spec['patterns']:
        for f in _matches(files, pattern):
            path_lower = f['path'].lower()
            if spec.get('require_coco_path_for_shards') and f['name'].startswith('train-') and ('coco' not in path_lower): continue
            if f not in out: out.append(f)
    return out
def _dataset_ready(spec, files) -> bool:
    if spec.get('required'):
        if not any((f['name'] in spec['required'] for f in files)): return False
    if spec.get('required_any'):
        if not any((_matches(files, p) for p in spec['required_any'])): return False
    return True
def _gb_from_df(value) -> float | None: m = __import__('re').search('([\\d.]+)\\s*G', value or ''); return float(m.group(1)) if m else None
def _select_named_files(files, data_dir):
    chosen = {}
    for f in files:
        rank = (0 if f['path'].startswith(data_dir.rstrip('/') + '/') else 1, len(f['path']), f['path']); old = chosen.get(f['name'])
        if old is None or rank < old[0]: chosen[f['name']] = (rank, f)
    return [v[1] for v in chosen.values()]
def _stage_local_files(target_prof, files, data_dir, timeout=60):
    files = _select_named_files(files, data_dir)
    if not files: return (files, True, '')
    parts = [f'mkdir -p {_q(data_dir)}']
    for f in files:
        link = f"{data_dir.rstrip('/')}/{f['name']}"
        if f['path'] == link: continue
        parts.append(f"ln -sfn {_q(f['path'])} {_q(link)}"); parts.append(f'test -s {_q(link)}')
    ok, out = _run_capture(target_prof, ' && '.join(parts) + '; echo STAGED', timeout); staged = [dict(f, path=f"{data_dir.rstrip('/')}/{f['name']}") for f in files]; return (staged, ok, out.strip()[-400:])
_IMAGE_PROBE = '\nimport json, os, sys\nimport pyarrow.parquet as pq\nBASE_DIRS = __BASE_DIRS__\nfor path in sys.argv[1:]:\n    result = {"path": path, "status": "unknown", "rows": None}\n    try:\n        pf = pq.ParquetFile(path)\n        result["rows"] = pf.metadata.num_rows\n        row = pf.read_row_group(0).slice(0, 1).to_pylist()[0]\n        image = row.get("image")\n        if isinstance(image, dict):\n            blob, ref = image.get("bytes"), image.get("path")\n        else:\n            blob, ref = None, image if isinstance(image, str) else None\n        if blob:\n            result["status"] = "embedded-bytes"\n        elif ref and os.path.isabs(ref) and os.path.exists(ref):\n            result["status"] = "external-abs-ok"\n            result["image_ref"] = ref\n        elif ref:\n            bases = [os.path.dirname(os.path.realpath(path))] + list(BASE_DIRS)\n            resolved = next((os.path.join(b, ref) for b in bases\n                             if os.path.exists(os.path.join(b, ref))), None)\n            if resolved:\n                result["status"] = "external-rel-ok"\n                result["image_ref"] = resolved\n            else:\n                result["status"] = "external-missing"\n                result["image_ref"] = ref\n                result["checked_bases"] = bases\n        else:\n            result["status"] = "no-image-bytes-or-path"\n    except Exception as exc:\n        result["status"] = "probe-error"\n        result["error"] = str(exc)[:240]\n    print("IMAGE_PROBE " + json.dumps(result, ensure_ascii=False))\n'
def _probe_parquet_images(prof, remote_python, paths, timeout=120, base_dirs=None):
    paths = list(dict.fromkeys((p for p in paths if p)))[:6]
    if not paths or not remote_python: return []
    script = _IMAGE_PROBE.replace('__BASE_DIRS__', repr(list(base_dirs or []))); encoded = base64.b64encode(script.encode('utf-8')).decode('ascii'); cmd = f'echo {encoded} | base64 -d | {_q(remote_python)} - ' + ' '.join((_q(p) for p in paths)); ok, out = _run_capture(prof, cmd, timeout); results = []
    for line in out.splitlines():
        if line.startswith('IMAGE_PROBE '):
            try: results.append(json.loads(line[len('IMAGE_PROBE '):]))
            except json.JSONDecodeError: pass
    if not ok and (not results): results = [{'path': p, 'status': 'probe-error', 'error': out[-240:]} for p in paths]
    return results
def _source_ssh_opts(source_prof) -> str: port = source_prof.get('port') or '22'; return f'ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -p {_q(port)}'
def _direct_pull(target_prof, source_prof, source_path: str, dest_path: str, is_dir: bool, timeout: int):
    user = source_prof.get('user') or 'root'; host = source_prof.get('host') or ''; ssh_opts = _source_ssh_opts(source_prof)
    if is_dir: cmd = f"set -e; mkdir -p {_q(Path(dest_path).parent)}; rsync -a --partial --timeout=120 -e {_q(ssh_opts)} {_q(f'{user}@{host}:{source_path.rstrip(chr(47))}/')} {_q(dest_path.rstrip('/') + '/')}"
    else: cmd = f"set -e; mkdir -p {_q(str(Path(dest_path).parent))}; rsync -a --partial --timeout=120 -e {_q(ssh_opts)} {_q(f'{user}@{host}:{source_path}')} {_q(dest_path)}"
    argv = ['ssh', '-A', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']; argv += lease._ssh_prefix(target_prof)[1:] + [cmd]
    try: proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc: return (False, str(exc)[:500])
    if proc.returncode != 0: out = ((proc.stdout or '') + (proc.stderr or '')).strip(); return (False, out[-800:])
    return (True, 'direct-rsync')
def _relay_stream(source_prof, target_prof, source_path: str, dest_path: str, is_dir: bool, timeout: int):
    if is_dir: parent = posixpath.dirname(source_path.rstrip('/')) or '/'; dest_parent = posixpath.dirname(dest_path.rstrip('/')) or '/'; src_name = posixpath.basename(source_path.rstrip('/')); src_cmd = f'tar -C {_q(parent)} -cf - {_q(src_name)}'; dst_cmd = f'mkdir -p {_q(dest_parent)}; tar -C {_q(dest_parent)} -xf -'
    else: tmp = dest_path + '.part'; src_cmd = f'cat -- {_q(source_path)}'; dst_cmd = f"mkdir -p {_q(posixpath.dirname(dest_path) or '/')}; cat > {_q(tmp)} && mv -f {_q(tmp)} {_q(dest_path)}"
    try: p_src = subprocess.Popen(lease._ssh_prefix(source_prof) + [src_cmd], stdout=subprocess.PIPE); assert p_src.stdout is not None; p_dst = subprocess.Popen(lease._ssh_prefix(target_prof) + [dst_cmd], stdin=p_src.stdout); p_src.stdout.close(); rc_dst = p_dst.wait(timeout=timeout); rc_src = p_src.wait(timeout=30)
    except (subprocess.TimeoutExpired, OSError) as exc:
        for p in (locals().get('p_src'), locals().get('p_dst')):
            if p is not None and p.poll() is None: p.kill()
        return (False, f'relay: {str(exc)[:400]}')
    if rc_src != 0 or rc_dst != 0: return (False, f'relay rc source={rc_src} target={rc_dst}')
    return (True, 'local-relay')
def _remote_path_info(prof, path: str, timeout=45):
    cmd = f"if [ -e {_q(path)} ]; then if [ -d {_q(path)} ]; then printf 'dir\\t'; du -sb {_q(path)} | cut -f1; else printf 'file\\t'; stat -c %s {_q(path)}; fi; else echo missing; fi"; ok, out = _run_capture(prof, cmd, timeout)
    if not ok: return None
    parts = out.strip().splitlines()[-1].split('\t') if out.strip() else ['missing']
    if parts[0] == 'missing': return {'exists': False}
    try: size = int(parts[1])
    except (IndexError, ValueError): size = 0
    return {'exists': True, 'kind': parts[0], 'size': size, 'path': path}
def _transfer_one(source_prof, target_prof, source_path: str, dest_path: str, is_dir: bool, timeout: int, allow_relay=True):
    ok, detail = _direct_pull(target_prof, source_prof, source_path, dest_path, is_dir, timeout); method = 'direct-rsync'
    if not ok:
        print(f'  [data] 实例直传失败，改用本机流中转：{detail.splitlines()[-1][:240]}', file=sys.stderr)
        if not allow_relay: return (False, 'direct-failed')
        ok, detail = _relay_stream(source_prof, target_prof, source_path, dest_path, is_dir, timeout); method = 'local-relay'
    return (ok, method if ok else detail)
def prepare_training_data(args, host, target_prof, profiles, settings, probe, remote_python='', remote_repo=''):
    mode = getattr(args, 'data_mode', 'sync'); data_dir_s = (getattr(args, 'data_dir', '') or posixpath.join(settings['AUTODL_WORK_ROOT'], 'data')).rstrip('/'); image_base_dirs = [data_dir_s, settings['AUTODL_WORK_ROOT'], remote_repo]; max_gb = float(getattr(args, 'data_max_gb', 20.0))
    if max_gb <= 0: lease._die(2, '--data-max-gb 必须为正数')
    max_bytes = max_gb * 1000000000.0; timeout = int(getattr(args, 'data_timeout', 1800))
    if timeout <= 0: lease._die(2, '--data-timeout 必须为正数')
    allow_relay = not getattr(args, 'data_no_relay', False); requested = getattr(args, 'dataset', None) or list(DEFAULT_DATASETS); unknown = [n for n in requested if n not in DATASET_SPECS]
    if unknown: lease._die(2, f"未知数据集 {unknown}；可选：{', '.join(DATASET_SPECS)}")
    names = [] if mode == 'off' else list(requested); explicit_paths = list(getattr(args, 'data_path', None) or []); record = {'mode': mode, 'dir': data_dir_s, 'datasets': {}, 'explicit_paths': [], 'transfers': [], 'warnings': [], 'image_checks': [], 'image_check_scope': '每个 parquet 的首个样本（冒烟检查，不证明全量图片完整）'}
    if mode == 'off' and (not explicit_paths): return record
    data_from = getattr(args, 'data_from', '') or ''
    if data_from and data_from.lower() == host: lease._die(2, '--data-from 不能是目标主机自身；目标机缺失的文件需从其他实例复制')
    peers = {name: prof for name, prof in profiles.items() if name != host and (not data_from or name == data_from.lower())}
    if data_from and data_from.lower() not in profiles: lease._die(2, f"未知数据源主机 '{data_from}'；可选：{', '.join(profiles)}")
    for path in explicit_paths:
        if not path.startswith('/'): lease._die(2, f'--data-path 必须是远端绝对路径，收到：{path}')
    all_patterns = sorted({p for n in names for p in DATASET_SPECS[n]['patterns']}); target_files = inventory(target_prof, all_patterns) if all_patterns else []
    if target_files is None: target_files = []; record['warnings'].append('目标机数据盘点失败')
    target_files = _select_named_files(target_files, data_dir_s); by_name = {f['name']: f for f in target_files}
    for name in names:
        spec = DATASET_SPECS[name]; mine = _matches_dataset(spec, target_files); ready = _dataset_ready(spec, mine); entry = {'ready': ready, 'usable': False, 'dest': data_dir_s, 'files': [f['path'] for f in mine], 'candidates': {}, 'images': []}; print(f"[data] {name}: {('FOUND' if ready else 'MISSING')} （本机匹配 {len(mine)} 个；{spec['description']}）")
        if ready:
            if mode == 'sync':
                mine, staged_ok, staged_err = _stage_local_files(target_prof, mine, data_dir_s)
                if not staged_ok: msg = f'{name} 软链到 {data_dir_s} 失败：{staged_err}'; entry['warning'] = msg; record['warnings'].append(msg)
            image_results = _probe_parquet_images(target_prof, remote_python, [f['path'] for f in mine], base_dirs=image_base_dirs); entry['images'] = image_results; record['image_checks'].extend(image_results); bad = [r for r in image_results if r.get('status') in ('external-missing', 'no-image-bytes-or-path')]; errors = [r for r in image_results if r.get('status') in ('probe-error',)]
            if bad: refs = ', '.join(sorted({r.get('image_ref') or r['path'] for r in bad})[:3]); msg = f'{name} 的 parquet 存在，但图片引用不可用（{refs}）；只复制 parquet 不能保证可训练。请用 --data-path 指定源主机上的图片目录（如 Flickr30k/images 或 COCO images 目录）一并同步。'; entry['warning'] = msg; record['warnings'].append(msg); print(f'  [data] {msg}')
            elif errors: msg = f"{name} 图片可用性探测失败：{errors[0].get('error') or errors[0]['status']}"; entry['warning'] = msg; record['warnings'].append(msg); print(f'  [data] {msg}')
            else: entry['usable'] = True; print(f"  [data] parquet 与图片引用检查通过：{', '.join(sorted({r['status'] for r in image_results}))}")
            entry['files'] = [f['path'] for f in mine]; record['datasets'][name] = entry; continue
        peer_files = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(peers))) as ex:
            futs = {ex.submit(inventory, prof, spec['patterns'], 45): peer for peer, prof in peers.items()}
            for fut in concurrent.futures.as_completed(futs):
                peer = futs[fut]
                try: files = fut.result()
                except Exception: files = None
                if files: files = _select_named_files(_matches_dataset(spec, files), data_dir_s)
                if files:
                    entry['candidates'][peer] = {'count': len(files), 'bytes': sum((f['size'] for f in files)), 'paths': [f['path'] for f in files][:20], 'complete_for_train': _dataset_ready(spec, files)}; print(f"  [data] 源候选 {peer}: {len(files)} 个文件，{sum((f['size'] for f in files)) / 1000000.0:.1f}MB（训练必需文件{('齐全' if _dataset_ready(spec, files) else '不全')}）")
                    if _dataset_ready(spec, files): peer_files[peer] = files
        if not peer_files:
            if entry['candidates']: msg = f'{name} 在其他主机只有部分文件，缺少训练必需的 parquet；未自动公网下载，请用 --data-path 精确指定完整来源。'
            else: msg = f'{name} 在其他可用主机也未找到；未自动公网下载。如确认公网下载是最后手段，请显式运行既有 train_on_AutoDL.py 数据准备流程。'
            entry['warning'] = msg; record['warnings'].append(msg); print(f'  [data] {msg}'); record['datasets'][name] = entry; continue
        if mode != 'sync': print(f'  [data] audit 模式不复制；需要时加 `--data-mode sync` 从其他实例直传。'); record['datasets'][name] = entry; continue
        source = max(peer_files, key=lambda p: sum((f['size'] for f in peer_files[p]))); candidates = _select_named_files(peer_files[source], data_dir_s); plan = [f for f in candidates if f['name'] not in by_name]; total = sum((f['size'] for f in plan))
        if total > max_bytes: msg = f'{name} 待传输 {total / 1000000000.0:.2f}GB 超过 --data-max-gb={max_bytes / 1000000000.0:g}GB；请提高上限、用 --data-path 精确选择，或使用 AutoDL 控制台跨实例拷贝数据盘。'; entry['warning'] = msg; record['warnings'].append(msg); print(f'  [data] {msg}'); record['datasets'][name] = entry; continue
        free_gb = _gb_from_df(probe.get('disk_data'))
        if free_gb is not None and total / 1000000000.0 + 1.0 > free_gb: msg = f'数据盘可用 {free_gb:.1f}GB，不足以安全传输 {total / 1000000000.0:.2f}GB；请先清理或扩容，未开始复制。'; lease._die(1, msg)
        for f in plan:
            dest = f['path']; print(f"  [data] {source}:{f['path']} -> {dest} ({f['size'] / 1000000.0:.1f}MB)"); ok, detail = _transfer_one(peers[source], target_prof, f['path'], dest, False, timeout, allow_relay)
            if not ok: msg = f"{name} 传输失败 {f['path']}: {detail}"; entry.setdefault('errors', []).append(msg); record['warnings'].append(msg); print(f'  [data] {msg}', file=sys.stderr); continue
            info = _remote_path_info(target_prof, dest, 60)
            if not info or not info.get('exists') or info.get('size') != f['size']: msg = f'{name} 传输后大小校验失败：{dest}'; entry.setdefault('errors', []).append(msg); record['warnings'].append(msg); print(f'  [data] {msg}', file=sys.stderr); continue
            transfer = {'dataset': name, 'source': source, 'source_path': f['path'], 'dest': dest, 'bytes': f['size'], 'method': detail}; record['transfers'].append(transfer); by_name[f['name']] = {'name': f['name'], 'path': dest, 'size': f['size']}; print(f'  [data] 完成（{detail}，大小校验一致）')
        mine = _matches_dataset(spec, list(by_name.values()))
        if mine:
            mine, staged_ok, staged_err = _stage_local_files(target_prof, mine, data_dir_s)
            if not staged_ok: msg = f'{name} 传输后软链到 {data_dir_s} 失败：{staged_err}'; record['warnings'].append(msg); print(f'  [data] {msg}', file=sys.stderr)
        entry['files'] = [f['path'] for f in mine]; entry['ready'] = _dataset_ready(spec, mine); image_results = _probe_parquet_images(target_prof, remote_python, [f['path'] for f in mine], base_dirs=image_base_dirs); entry['images'] = image_results; record['image_checks'].extend(image_results); bad = [r for r in image_results if r.get('status') in ('external-missing', 'no-image-bytes-or-path')]; errors = [r for r in image_results if r.get('status') == 'probe-error']
        if bad: msg = f'{name} 已复制 parquet，但目标机图片引用仍不可用；请用 --data-path 同步对应图片目录（保持原绝对路径）。'; entry['warning'] = msg; record['warnings'].append(msg); print(f'  [data] {msg}')
        elif errors: msg = f"{name} 复制后图片探测失败：{errors[0].get('error') or errors[0]['status']}"; entry['warning'] = msg; record['warnings'].append(msg)
        else: entry['usable'] = True; print(f'  [data] {name} parquet 与图片引用检查通过')
        record['datasets'][name] = entry
    explicit_reserved = 0
    for path in explicit_paths:
        path = path.rstrip('/'); item = {'path': path, 'dest': '', 'source': '', 'ok': False}; existing = _remote_path_info(target_prof, path)
        if existing and existing.get('exists') and (existing.get('kind') == 'file'): item.update({'ok': True, 'skipped': 'file-already-exists', 'dest': path}); print(f'[data] --data-path 文件 {path} 已存在，跳过'); record['explicit_paths'].append(item); continue
        source_names = [data_from.lower()] if data_from and data_from.lower() != host else list(peers); chosen = None
        for peer in source_names:
            if peer not in profiles: continue
            info = _remote_path_info(profiles[peer], path)
            if info and info.get('exists'): chosen = (peer, info); break
        if not chosen: msg = f'--data-path 在目标机及候选源主机均不存在：{path}'; record['warnings'].append(msg); record['explicit_paths'].append(item); lease._die(2, msg)
        peer, info = chosen; dest = path
        if existing and existing.get('exists'): print(f'[data] 目录 {path} 已存在，按 rsync/tar 增量补全（不删除目标额外文件）')
        item.update({'source': peer, 'dest': dest, 'kind': info['kind'], 'bytes': info['size']}); print(f"[data] 显式路径 {peer}:{path} ({info['kind']}, {info['size'] / 1000000000.0:.2f}GB) -> 同路径 {dest}")
        if info['size'] > max_bytes: lease._die(1, f'{path} 超过 --data-max-gb={max_bytes / 1000000000.0:g}GB；确需传输请提高上限，超大数据优先用控制台跨实例拷贝。')
        free_text = probe.get('disk_data') if dest.startswith('/root/autodl-tmp') else probe.get('disk_root'); free_gb = _gb_from_df(free_text); need_gb = (info['size'] + explicit_reserved) / 1000000000.0
        if free_gb is not None and need_gb + 1.0 > free_gb: lease._die(1, f'目标盘可用 {free_gb:.1f}GB，不足以安全传输 {need_gb:.2f}GB（含本批前序路径）；未开始复制 {path}。')
        ok, detail = _transfer_one(profiles[peer], target_prof, path, dest, info['kind'] == 'dir', timeout, allow_relay)
        if not ok: lease._die(2, f'显式数据路径传输失败 {path}: {detail}')
        item['ok'] = True; item['method'] = detail; explicit_reserved += info['size']; record['transfers'].append({'dataset': 'explicit', 'source': peer, 'source_path': path, 'dest': dest, 'bytes': info['size'], 'method': detail}); record['explicit_paths'].append(item); print(f'[data] 显式路径完成（{detail}）')
    print(f'[data] 数据目录：{data_dir_s}（训练包装器通常会在 AUTODL_WORK_ROOT/data 下自动发现）')
    if record['warnings']: print(f"[data] 完成但有 {len(record['warnings'])} 条警告；详见 last_prepare.data.warnings")
    return record
