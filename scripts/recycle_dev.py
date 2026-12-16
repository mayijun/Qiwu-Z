#!/usr/bin/env python
"""dev/ 回收巡检：找出一次性实验脚本，供实验收尾时删除。

判定完全基于仓库现有证据，不做语义猜测：

  blocked   仍被其它代码 import，或仍被现行文档 / 启动脚本引用 → 绝不删除
  experiment  docstring 带实验编号（C123）或 argparse 默认值写死远程路径 / run
  orphan    没有任何 import、文档、脚本引用（通用小工具常落在这里，默认只报告不删除）

用法::

    python scripts/recycle_dev.py                    # 只报告（默认 dry-run）
    python scripts/recycle_dev.py --only experiment  # 只把实验绑定脚本列为候选（默认）
    python scripts/recycle_dev.py --only orphan      # 把零引用脚本列为候选
    python scripts/recycle_dev.py --only both --apply --with-tests
                                                     # 删除候选，同时删随脚本退役的工具测试
    python scripts/recycle_dev.py --purge-cache       # 顺带清掉可再生的 __pycache__
    python scripts/recycle_dev.py --json             # 机器可读

删除前的保护：
  * 硬白名单（派发入口、运维工具、dev/common）永不删除；
  * 被生产代码（model/training/evaluation/inference/data_prepare）或架构测试引用的脚本永不删除；
  * 只按精确文件名删除，不用通配符。
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = re.compile(r'\bC\d{2,3}\b')
PATH_DEFAULT = re.compile(r"""default\s*=\s*(['"])(?P<value>.*?)\1""")
BAD_DEFAULT = re.compile(r'(/root/|autodl|/home/|runs/|tf-logs|\.ckpt|\.pt$|\.npz$)')
PRODUCTION_PACKAGES = {'model', 'training', 'evaluation', 'inference', 'data_prepare'}
ALWAYS_KEEP = {
    '__init__', 'autodl_lease', 'autodl_queue', 'diag', 'monitor_remote', 'probe', 'summarize',
}
PY_SCAN_DIRS = ['dev', 'tests', 'scripts', 'model', 'training', 'evaluation',
                'inference', 'data_prepare']
DOC_PATTERNS = ['*.md', 'math/*.md', 'docs/*.md', 'dev/*.sh', 'scripts/*.sh']


def iter_py() -> list[Path]:
    files = []
    for name in PY_SCAN_DIRS:
        files.extend(p for p in (ROOT / name).rglob('*.py') if '__pycache__' not in p.parts)
    return files


def doc_files() -> list[Path]:
    files = []
    for pattern in DOC_PATTERNS:
        files.extend(ROOT.glob(pattern))
    return [p for p in files if p.is_file()]


def imports_in(path: Path) -> tuple[set[str], set[str]]:
    """返回 (根包集合, dev 子模块集合)。"""
    try:
        tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
    except SyntaxError:
        return set(), set()
    roots, dev_modules = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split('.')
                roots.add(parts[0])
                if parts[0] == 'dev' and len(parts) > 1:
                    dev_modules.add(parts[1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split('.')
            roots.add(parts[0])
            if parts[0] == 'dev' and len(parts) > 1:
                dev_modules.add(parts[1])
    return roots, dev_modules


def build_reference_index(dev_names: set[str]):
    """统计每个 dev 模块被哪些文件引用。"""
    referenced_by: dict[str, set[str]] = {name: set() for name in dev_names}
    tests_by_module: dict[str, set[Path]] = {name: set() for name in dev_names}
    for path in iter_py():
        rel = path.relative_to(ROOT).as_posix()
        roots, dev_modules = imports_in(path)
        text = path.read_text(encoding='utf-8', errors='replace')
        for name in dev_names:
            if path.stem == name and path.parent.name == 'dev':
                continue  # 自己
            # import 形式
            if name in dev_modules:
                referenced_by[name].add(rel)
                if 'tests' in path.parts:
                    tests_by_module[name].add(path)
                if roots & PRODUCTION_PACKAGES:
                    referenced_by[name].add('PRODUCTION')
            # 路径 / docstring / importlib 动态加载形式：按独立标识符匹配，
            # 覆盖 `dev/x.py`、`x.py` 与裸名提及（保守：提及即视为仍被引用）。
            if re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', text):
                referenced_by[name].add(f'{rel}(文本引用)')
    for path in doc_files():
        text = path.read_text(encoding='utf-8', errors='replace')
        for name in dev_names:
            # 允许 `dev/probe_x.py` 这类路径写法命中：只要求前后不是标识符字符。
            if re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', text):
                referenced_by[name].add(path.relative_to(ROOT).as_posix())
    return referenced_by, tests_by_module


def classify(path: Path) -> dict:
    name = path.stem
    text = path.read_text(encoding='utf-8', errors='replace')
    try:
        doc = ast.get_docstring(ast.parse(text)) or ''
    except SyntaxError:
        doc = ''
    reasons = []
    hit = EXPERIMENT_ID.search(doc)
    if hit:
        reasons.append(f'experiment_id:{hit.group(0)}')
    for match in PATH_DEFAULT.finditer(text):
        value = match.group('value')
        if value and BAD_DEFAULT.search(value):
            reasons.append(f'hardcoded_default:{value}')
            break
    return {
        'name': name,
        'path': path,
        'lines': len(text.splitlines()),
        'bytes': path.stat().st_size,
        'reasons': reasons,
    }


def collect(only: str, keep: set[str]):
    dev_files = sorted(p for p in (ROOT / 'dev').glob('*.py') if p.name != '__init__.py')
    dev_names = {p.stem for p in dev_files}
    referenced_by, tests_by_module = build_reference_index(dev_names)
    rows = []
    for path in dev_files:
        item = classify(path)
        name = item['name']
        refs = referenced_by.get(name, set())
        blocked = [r for r in refs if r != 'PRODUCTION']
        if name in ALWAYS_KEEP or name in keep:
            status = 'keep'
        elif 'PRODUCTION' in refs or blocked:
            status = 'blocked'
        elif item['reasons']:
            status = 'experiment'
        else:
            status = 'orphan'
        item.update(status=status, refs=sorted(blocked)[:4],
                    ref_count=len(blocked), tests=sorted(tests_by_module.get(name, set())))
        rows.append(item)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', choices=['orphan', 'experiment', 'both'], default='experiment')
    parser.add_argument('--apply', action='store_true', help='真正删除（默认只报告）')
    parser.add_argument('--with-tests', action='store_true',
                        help='同时删除只服务于被删脚本的工具测试')
    parser.add_argument('--purge-cache', action='store_true',
                        help='顺带删除 dev/ 与 tests/ 下可再生的 __pycache__')
    parser.add_argument('--keep', default='', help='逗号分隔的额外保留名单')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)

    keep = {x.strip() for x in args.keep.split(',') if x.strip()}
    rows = collect(args.only, keep)
    wanted = {'experiment'} if args.only == 'experiment' else (
        {'orphan'} if args.only == 'orphan' else {'experiment', 'orphan'})
    candidates = [r for r in rows if r['status'] in wanted]
    orphans = [r for r in rows if r['status'] == 'orphan']

    if args.json:
        print(json.dumps([{k: v for k, v in r.items() if k not in ('path', 'tests')}
                          | {'tests': [t.name for t in r['tests']]}
                          for r in rows], ensure_ascii=False, indent=2))
    else:
        print(f"{'状态':10s} {'KB':>6s} {'行':>5s}  脚本 / 原因")
        for row in sorted(rows, key=lambda r: (r['status'], -r['bytes'])):
            reason = ','.join(row['reasons']) or '-'
            if row['status'] == 'blocked':
                reason = f"引用{row['ref_count']}处: {','.join(row['refs'][:2])}"
            print(f"{row['status']:10s} {row['bytes'] / 1024:6.1f} {row['lines']:5d}  "
                  f"{row['name']:44s} {reason}")
        total = sum(r['bytes'] for r in candidates)
        print(f"\n候选 {len(candidates)} 个，{total / 1024:.0f}KB；"
              f"blocked {sum(1 for r in rows if r['status'] == 'blocked')} 个")
        if orphans and args.only == 'experiment':
            print(f"另有 {len(orphans)} 个零引用脚本（多为通用小工具），"
                  f"确认不再使用后加 --only orphan 才会列为删除候选")

    if not args.apply:
        if not args.json:
            print('[recycle] dry-run：确认无误后加 --apply 删除')
        return 0

    removed = 0
    for row in candidates:
        row['path'].unlink()
        removed += 1
        print(f"[recycle] 删除 dev/{row['path'].name}")
        if args.with_tests:
            for test in row['tests']:
                if not test.exists():
                    continue
                roots, _ = imports_in(test)
                if roots & PRODUCTION_PACKAGES:
                    print(f"[recycle] 保留架构测试 {test.name}（同时引用生产代码）")
                    continue
                test.unlink()
                print(f"[recycle] 删除工具测试 {test.name}")
    print(f'[recycle] 完成：删除 {removed} 个脚本')
    if args.purge_cache:
        purged = 0
        for cache in list((ROOT / 'dev').rglob('__pycache__')) + list((ROOT / 'tests').rglob('__pycache__')):
            for item in cache.rglob('*'):
                if item.is_file():
                    item.unlink()
                    purged += 1
            for item in sorted(cache.rglob('*'), reverse=True):
                if item.is_dir():
                    item.rmdir()
            cache.rmdir()
        print(f'[recycle] 清掉 {purged} 个 __pycache__ 文件（可再生）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
