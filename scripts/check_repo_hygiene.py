#!/usr/bin/env python
"""dev/ 与 tests/ 的准入硬闸门（新增文件检查）。

规范来源：AGENTS.md「dev/ 目录通用化约束」「tests/ 目录准入约束」。

只检查**新增**文件，历史文件不动，避免一次性重写全仓库。

用法::

    python scripts/check_repo_hygiene.py                # 检查 git 暂存区的新增文件（pre-commit）
    python scripts/check_repo_hygiene.py --files a.py b.py
    python scripts/check_repo_hygiene.py --all           # 巡检现有文件（只报告，不阻塞）

退出码：发现 error 时为 1（--all 下默认仍为 0，除非加 --strict）。

dev/ 新增规则
  D1 一次性实验绑定：模块 docstring 出现实验编号（C123 形式）
  D2 硬编码默认值：argparse 的 default= 指向具体远程路径 / run 目录 / 特征文件
  D3 未参数化：既没有 argparse 参数，也不在任何派发入口内（diag/probe/summarize）
  D4 变体分叉命名：_v2 / _new / _fix / _old / _nonlinear / _again 等后缀
  D5 未登记：新增顶层 dev/*.py 必须在 dev/registry.toml 的 [[tool]] 中说明可复用口径

tests/ 新增规则
  T1 文件名带实验编号（test_c313_*.py）
  T2 模块 docstring 缺少公式路由（§x.y）
  T3 只测 dev 工具：import dev 且完全不碰生产包
"""
from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISPATCHERS = {'diag', 'probe', 'summarize'}
EXPERIMENT_ID = re.compile(r'\bC\d{2,3}\b')
ROUTE = re.compile(r'§\s*\d')
VARIANT_SUFFIX = re.compile(r'(_v\d+|_new|_fix\d*|_old|_nonlinear|_again)$')
BAD_DEFAULT = re.compile(
    r'(/root/|autodl|/home/|runs/|tf-logs|\.ckpt|\.pt$|\.npz$|\.log$)')
PATH_DEFAULT = re.compile(r"""default\s*=\s*(['"])(?P<value>.*?)\1""")
PRODUCTION_PACKAGES = {'model', 'training', 'evaluation', 'inference', 'data_prepare'}


def staged_added() -> list[Path]:
    """git 暂存区里新增（A）的 py 文件。"""
    try:
        out = subprocess.run(
            ['git', 'diff', '--cached', '--name-status', '--diff-filter=A'],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    files = []
    for line in out.splitlines():
        parts = line.split('\t')
        if len(parts) >= 2 and parts[0].startswith('A') and parts[1].endswith('.py'):
            files.append(ROOT / parts[1])
    return files


def module_docstring(tree: ast.Module) -> str:
    return ast.get_docstring(tree) or ''


def imports_of(tree: ast.Module) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split('.')[0])
    return names


def registered_tools() -> set[str]:
    path = ROOT / 'dev' / 'registry.toml'
    if not path.is_file():
        return set()
    data = tomllib.loads(path.read_text(encoding='utf-8'))
    return {str(item.get('name', '')).strip() for item in data.get('tool', [])}


def check_dev(path: Path, tree: ast.Module, registry: set[str]) -> list[str]:
    """返回该 dev 新增文件违反的规则说明。"""
    issues = []
    name = path.stem
    rel = path.relative_to(ROOT)
    source = path.read_text(encoding='utf-8', errors='replace')
    doc = module_docstring(tree)

    hit = EXPERIMENT_ID.search(doc)
    if hit:
        issues.append(
            f'{rel}: D1 一次性实验绑定（docstring 含 {hit.group(0)}）；'
            f'实验专用脚本应放 /tmp/<task>/ 或 experiments/<date>_<slug>/scripts/')

    for match in PATH_DEFAULT.finditer(source):
        value = match.group('value')
        if value and BAD_DEFAULT.search(value):
            issues.append(
                f'{rel}: D2 硬编码默认值 default={value!r}；'
                f'应改为必填参数，由调用方传入 ckpt/run/特征路径')

    has_args = 'argparse' in imports_of(tree) and 'add_argument' in source
    if not has_args and name not in DISPATCHERS:
        issues.append(
            f'{rel}: D3 未参数化（没有 argparse 参数）；'
            f'通用工具须通过 CLI 接收分析对象，或并入 dev/diag.py|probe.py|summarize.py 的子命令')

    if VARIANT_SUFFIX.search(name):
        issues.append(
            f'{rel}: D4 变体分叉命名；同口径变体应作为既有入口的参数分支，不新建脚本')

    if name not in DISPATCHERS and name not in registry:
        issues.append(
            f'{rel}: D5 未登记；在 dev/registry.toml 追加 [[tool]] 条目'
            f'（name/family/why），说明换模型后为何仍可用')
    return issues


def check_tests(path: Path, tree: ast.Module) -> list[str]:
    issues = []
    rel = path.relative_to(ROOT)
    name = path.stem
    doc = module_docstring(tree)
    names = imports_of(tree)

    if re.search(r'(^|_)c\d{2,3}(_|$)', name):
        issues.append(
            f'{rel}: T1 文件名带实验编号；测试应绑定架构能力，'
            f'实验专属校验写在 experiments/ 报告或 /tmp/<task>/')

    if not ROUTE.search(doc):
        issues.append(
            f'{rel}: T2 docstring 缺少公式路由；首句须写明能力名与 §x.y（AGENTS.md tests 准入）')

    if 'dev' in names and not (names & PRODUCTION_PACKAGES):
        issues.append(
            f'{rel}: T3 只测 dev 工具；工具级单测不进入 tests/，'
            f'需要时用 dev/recycle_dev.py 随脚本一起回收')
    return issues


def audit(files: list[Path]) -> tuple[list[str], int]:
    registry = registered_tools()
    issues, checked = [], 0
    for path in files:
        if not path.is_file():
            continue
        rel_parts = path.relative_to(ROOT).parts
        if rel_parts[0] not in ('dev', 'tests'):
            continue
        if path.name == '__init__.py':
            continue
        if len(rel_parts) > 2 and rel_parts[1] == 'common':
            continue  # dev/common 是共享原语库，规则不同于入口脚本
        try:
            tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
        except SyntaxError as exc:
            issues.append(f'{path.relative_to(ROOT)}: 语法错误 {exc}')
            continue
        checked += 1
        if rel_parts[0] == 'dev':
            issues.extend(check_dev(path, tree, registry))
        else:
            issues.extend(check_tests(path, tree))
    return issues, checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--staged', action='store_true',
                        help='检查 git 暂存区新增文件（默认）')
    parser.add_argument('--files', nargs='*', default=None, help='显式指定文件')
    parser.add_argument('--all', action='store_true', help='巡检现有 dev/tests 文件（只报告）')
    parser.add_argument('--strict', action='store_true', help='--all 下也以非零码退出')
    args = parser.parse_args(argv)

    if args.files is not None:
        files = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.files]
        mode = 'files'
    elif args.all:
        files = sorted(list((ROOT / 'dev').glob('*.py')) + list((ROOT / 'tests').glob('*.py')))
        mode = 'all'
    else:
        files = staged_added()
        mode = 'staged'

    if not files:
        print('[hygiene] 没有需要检查的新增文件')
        return 0

    issues, checked = audit(files)
    for item in issues:
        print(f'[hygiene] {item}')
    print(f'[hygiene] mode={mode} 检查 {checked} 个文件，问题 {len(issues)} 条')

    if not issues:
        return 0
    if mode != 'all' or args.strict:
        print('[hygiene] 拒绝提交：按 AGENTS.md 的 dev/、tests/ 准入规则整改后重试；'
              '确属紧急可用 git commit --no-verify 并在提交信息说明原因')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
