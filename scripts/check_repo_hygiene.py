#!/usr/bin/env python
"""dev/、tests/ 与文档索引的准入硬闸门。

规范来源：AGENTS.md「dev/ 目录通用化约束」「tests/ 目录准入约束」，
以及 Experiments.md / math.md 的索引分层与按需阅读约束。

只检查**新增/改动**文件，历史文件不整体重写。

用法::

    python scripts/check_repo_hygiene.py                # 检查 git 暂存区新增代码与改动索引（pre-commit）
    python scripts/check_repo_hygiene.py --files a.py docs/experiments/findings.md
    python scripts/check_repo_hygiene.py --all           # 巡检现有 dev/tests 与文档索引（只报告）
    python scripts/check_repo_hygiene.py --docs          # 只巡检文档索引/默认入口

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

文档索引规则（docs/experiments/archive/ 与 experiments/ 豁免）
  I1 单行过长：索引表行/默认入口行超过字符上限，避免 grep/Read 一次吐出巨量 token
  I2 表格列数不符：索引表行含未转义的 | 或列数与约定不符
  I3 文件过大：索引/默认入口单文件字符数超过上限，防止再次膨胀
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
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
PIPE_SPLIT = re.compile(r'(?<!\\)\|')
SEPARATOR_ROW = re.compile(r'^\|?[\s:|-]+\|?$')

# 文档索引/默认入口的防膨胀阈值；archive/ 与 experiments/ 不在此列。
DOC_RULES = [
    {'glob': 'math/section-index.md', 'max_chars': 120_000, 'max_line': 300, 'cols': 3},
    {'glob': 'math/function-index/README.md', 'max_chars': 14_000, 'max_line': 550},
    {'glob': 'math/function-index/*.md', 'max_chars': 20_000, 'max_line': 450, 'cols': 4},
    {'glob': 'docs/experiments/experiment-index/README.md',
     'max_chars': 8_000, 'max_line': 400},
    {'glob': 'docs/experiments/experiment-index/*.md',
     'max_chars': 55_000, 'max_line': 400, 'cols': 5},
    {'glob': 'docs/experiments/current-status.md', 'max_chars': 16_000, 'max_line': 1200},
    {'glob': 'docs/experiments/findings.md', 'max_chars': 30_000, 'max_line': 1000},
    {'glob': 'docs/experiments/closed-directions.md', 'max_chars': 10_000, 'max_line': 700},
    {'glob': 'docs/experiments/hypotheses.md', 'max_chars': 20_000, 'max_line': 800},
    {'glob': 'Experiments.md', 'max_chars': 8_000, 'max_line': 500},
    {'glob': 'math.md', 'max_chars': 10_000, 'max_line': 400},
]
DOC_EXEMPT_PREFIXES = ('docs/experiments/archive/', 'experiments/')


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


def staged_changed_docs() -> list[Path]:
    """git 暂存区里新增/修改的受管文档索引与默认入口。"""
    try:
        out = subprocess.run(
            ['git', 'diff', '--cached', '--name-only', '--diff-filter=ACMR'],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    files = []
    for line in out.splitlines():
        path = ROOT / line.strip()
        if path.is_file() and doc_rule_for(line.strip()):
            files.append(path)
    return files


def doc_rule_for(rel: str) -> dict | None:
    """返回匹配的文档索引规则（先匹配先得）。"""
    if rel.startswith(DOC_EXEMPT_PREFIXES):
        return None
    for rule in DOC_RULES:
        if fnmatch.fnmatch(rel, rule['glob']):
            return rule
    return None


def all_doc_files() -> list[Path]:
    files = []
    for rule in DOC_RULES:
        for path in sorted(ROOT.glob(rule['glob'])):
            if path.is_file() and path not in files:
                files.append(path)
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


def audit_docs(files: list[Path]) -> tuple[list[str], int]:
    """检查受管文档索引/默认入口的行宽、表格列数与文件大小。"""
    issues, checked = [], 0
    for path in files:
        if not path.is_file():
            continue
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            continue
        rule = doc_rule_for(rel)
        if not rule:
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        checked += 1
        if len(text) > rule['max_chars']:
            issues.append(
                f'{rel}: I3 文件过大（{len(text)} 字符 > {rule["max_chars"]}）；'
                f'索引只做定位，长文/读数移入分册正文或实验 README/raw')
        for lineno, line in enumerate(text.splitlines(), 1):
            if len(line) > rule['max_line']:
                issues.append(
                    f'{rel}:{lineno}: I1 单行过长（{len(line)} 字符 > {rule["max_line"]}）；'
                    f'索引行应压缩为短定位信息，避免 grep/Read 一次吐出巨量 token')
            cols = rule.get('cols')
            if cols and line.startswith('|') and not SEPARATOR_ROW.match(line.strip()):
                cells = len(PIPE_SPLIT.split(line.strip().strip('|')))
                if cells != cols:
                    issues.append(
                        f'{rel}:{lineno}: I2 表格列数不符（{cells} != {cols}）；'
                        f'检查是否含未转义的 | 或列结构漂移')
    return issues, checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--staged', action='store_true',
                        help='检查 git 暂存区新增代码与改动索引（默认）')
    parser.add_argument('--files', nargs='*', default=None, help='显式指定文件')
    parser.add_argument('--all', action='store_true',
                        help='巡检现有 dev/tests 与文档索引（只报告）')
    parser.add_argument('--docs', action='store_true', help='只巡检文档索引/默认入口')
    parser.add_argument('--strict', action='store_true', help='--all 下也以非零码退出')
    args = parser.parse_args(argv)

    doc_files: list[Path] = []
    if args.files is not None:
        files = [Path(f) if Path(f).is_absolute() else ROOT / f for f in args.files]
        mode = 'files'
        for path in files:
            try:
                rel = path.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                continue
            if doc_rule_for(rel):
                doc_files.append(path)
        files = [p for p in files if p not in doc_files]
    elif args.docs:
        files, doc_files = [], all_doc_files()
        mode = 'docs'
    elif args.all:
        files = sorted(list((ROOT / 'dev').glob('*.py')) + list((ROOT / 'tests').glob('*.py')))
        doc_files = all_doc_files()
        mode = 'all'
    else:
        files = staged_added()
        doc_files = staged_changed_docs()
        mode = 'staged'

    if not files and not doc_files:
        print('[hygiene] 没有需要检查的新增文件')
        return 0

    issues, checked = audit(files)
    doc_issues, doc_checked = audit_docs(doc_files)
    issues += doc_issues
    checked += doc_checked
    for item in issues:
        print(f'[hygiene] {item}')
    print(f'[hygiene] mode={mode} 检查 {checked} 个文件，问题 {len(issues)} 条')

    if not issues:
        return 0
    if mode != 'all' or args.strict:
        print('[hygiene] 拒绝提交：按 AGENTS.md 的 dev/、tests/ 准入规则与文档索引约束整改后重试；'
              '确属紧急可用 git commit --no-verify 并在提交信息说明原因')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
