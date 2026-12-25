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
    python scripts/check_repo_hygiene.py --docs --fix    # 自动压缩超长表格链接列（前 N 个 + 等N个）

退出码：发现 error 时为 1（--all 下默认仍为 0，除非加 --strict）。
--staged 审计的是 git 暂存区内容（而非工作区），避免暂存与工作区不一致时漏检。
文档索引规则 I1/I3/I4/I5 默认按 warning 处理（不阻断提交）；I2（表格列数不符）
仍为 error。需要旧行为时显式加 --strict-docs。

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
  I4 单次增长过大：一次提交给索引文件新增字符超过其容量 20%，应把详细读数写到
     实验 README 或新建 archive 页面，索引只留定位/压缩结论
  I5 单元格过长：索引表单个单元格超过列上限（如 Lean 链接列堆叠过多链接），
     从源头阻止单格膨胀拖垮整行；--docs --fix 可把超长链接列压成「前 N 个 + 等N个」
  容量 ≥80% 时打印 warn（不阻断提交），写文档前可用 --budget 查看全部预算
  默认 I1/I3/I4/I5 只作为 warning；--strict-docs 可恢复为阻断提交。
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
EXPERIMENT_ID = re.compile(r'\b(?:C\d{2,3}|[EADP]\d{3})\b')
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
    {'glob': 'math/section-index.md', 'max_chars': 4_000, 'max_line': 300,
     'cols': 3, 'max_cell': [80, 100, 20]},
    {'glob': 'math/section-index/*.md', 'max_chars': 50_000, 'max_line': 300,
     'cols': 3, 'max_cell': [130, 180, 20]},
    {'glob': 'math/function-index/README.md', 'max_chars': 14_000, 'max_line': 550},
    {'glob': 'math/function-index/*.md', 'max_chars': 20_000, 'max_line': 450,
     'cols': 4, 'max_cell': [80, 200, 30, 320]},
    {'glob': 'docs/experiments/experiment-index/README.md',
     'max_chars': 8_000, 'max_line': 400},
    {'glob': 'docs/experiments/experiment-index/*.md',
     'max_chars': 55_000, 'max_line': 404, 'cols': 5,
     'max_cell': [20, 160, 140, 260, 180]},
    {'glob': 'docs/experiments/current-status.md', 'max_chars': 16_000, 'max_line': 1200},
    {'glob': 'docs/experiments/findings.md', 'max_chars': 30_000, 'max_line': 1000},
    {'glob': 'docs/experiments/closed-directions.md', 'max_chars': 10_000, 'max_line': 700},
    {'glob': 'docs/experiments/hypotheses.md', 'max_chars': 20_000, 'max_line': 800},
    {'glob': 'Experiments.md', 'max_chars': 8_000, 'max_line': 500},
    {'glob': 'math.md', 'max_chars': 10_000, 'max_line': 400},
]
DOC_EXEMPT_PREFIXES = ('docs/experiments/archive/', 'experiments/')
WARN_RATIO = 0.80
GROWTH_RATIO = 0.20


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


LINK_ITEM = re.compile(r'\[[^\]]+\]\([^)]+\)')
LINK_SUFFIX = re.compile(r'\s*等(\d+)个\s*$')
LINK_SEP = re.compile(r'\s+·\s+|\s*、\s*|\s+/\s+')


def staged_text(rel: str) -> str | None:
    """取 git 暂存区（index）版本文本；不存在或 git 不可用时返回 None。"""
    try:
        out = subprocess.run(
            ['git', 'show', f':{rel}'], cwd=ROOT,
            capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.decode('utf-8', errors='replace')


def cell_limits(rule: dict) -> list[int] | None:
    """返回按列索引的单元格长度上限；未配置或配置不合法时返回 None。"""
    limits, cols = rule.get('max_cell'), rule.get('cols')
    if not limits or not cols:
        return None
    if isinstance(limits, int):
        return [limits] * cols
    if len(limits) != cols:
        return None
    return limits


def parse_link_list(cell: str) -> tuple[list[str], int] | None:
    """解析「链接 · 链接 · 等N个」单元格；不是纯链接列表时返回 None。"""
    suffix = LINK_SUFFIX.search(cell)
    total = int(suffix.group(1)) if suffix else None
    body = cell[:suffix.start()].strip() if suffix else cell.strip()
    if not body:
        return None
    parts = [p.strip() for p in LINK_SEP.split(body) if p.strip()]
    if len(parts) < 2 or not all(LINK_ITEM.fullmatch(p) for p in parts):
        return None
    return parts, (total if total is not None else len(parts))


def compact_overlong_links(text: str, rule: dict) -> tuple[str, list[str]]:
    """把超长表格行中的纯链接列压成「前 N 个 + 等N个」（保持已有约定）。"""
    limits = cell_limits(rule)
    if not limits:
        return text, []
    max_line = rule['max_line']
    out, changes = [], []
    for lineno, line in enumerate(text.splitlines(), 1):
        raw = line.strip()
        if not raw.startswith('|') or not raw.endswith('|') or SEPARATOR_ROW.match(raw):
            out.append(line)
            continue
        cells = [c.strip() for c in PIPE_SPLIT.split(raw.strip('|'))]
        if len(cells) != len(limits):
            out.append(line)
            continue
        if len(line) <= max_line and all(len(c) <= lim for c, lim in zip(cells, limits)):
            out.append(line)
            continue
        new_cells = list(cells)
        touched = False
        for j in sorted(range(len(cells)), key=lambda x: -len(cells[x])):
            parsed = parse_link_list(new_cells[j])
            if not parsed:
                continue
            parts, total = parsed
            if len(parts) <= 1:
                continue
            if len(new_cells[j]) <= limits[j] and len('| ' + ' | '.join(new_cells) + ' |') <= max_line:
                continue
            chosen = None
            for k in range(min(3, len(parts) - 1), -1, -1):
                cand = ' · '.join(parts[:k])
                suffix = f' · 等{total}个' if k < len(parts) else ''
                cand = (cand + suffix).lstrip(' ·')
                trial = list(new_cells)
                trial[j] = cand
                if len(cand) <= limits[j] and len('| ' + ' | '.join(trial) + ' |') <= max_line:
                    chosen = cand
                    break
            if chosen is None:
                for k in range(min(3, len(parts) - 1), -1, -1):
                    cand = ' · '.join(parts[:k])
                    suffix = f' · 等{total}个' if k < len(parts) else ''
                    cand = (cand + suffix).lstrip(' ·')
                    if len(cand) <= limits[j]:
                        chosen = cand
                        break
            if chosen is not None and chosen != new_cells[j]:
                new_cells[j] = chosen
                touched = True
        if touched:
            new_line = '| ' + ' | '.join(new_cells) + ' |'
            out.append(new_line)
            changes.append(f'L{lineno}: 压缩链接列（{len(line)} → {len(new_line)} 字符）')
        else:
            out.append(line)
    new_text = '\n'.join(out)
    if text.endswith('\n'):
        new_text += '\n'
    return new_text, changes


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

    if re.search(r'(^|_)(?:c\d{2,3}|[eadp]\d{3})(_|$)', name, re.I):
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


def audit_docs(files: list[Path], use_index: bool = False) -> tuple[list[str], list[str], int]:
    """检查受管文档索引/默认入口的行宽、单元格、表格列数与文件大小。

    返回 (issues, warnings, checked)；warnings 只提示不阻断提交。
    use_index=True 时审计 git 暂存区内容（--staged），避免工作区已修但暂存未修漏检。
    """
    issues, warnings, checked = [], [], 0
    for path in files:
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            continue
        rule = doc_rule_for(rel)
        if not rule:
            continue
        if use_index:
            text = staged_text(rel)
            if text is None:
                continue
        else:
            if not path.is_file():
                continue
            text = path.read_text(encoding='utf-8', errors='replace')
        checked += 1
        size, limit = len(text), rule['max_chars']
        if size > limit:
            issues.append(
                f'{rel}: I3 文件过大（{size} 字符 > {limit}）；'
                f'索引只做定位，长文/读数移入分册正文或实验 README/raw')
        elif size >= limit * WARN_RATIO:
            warnings.append(
                f'{rel}: 容量预警（{size}/{limit} = {size / limit * 100:.1f}%，'
                f'剩余 {limit - size} 字符）；新增前先按维护规则拆分/归档')
        limits = cell_limits(rule)
        for lineno, line in enumerate(text.splitlines(), 1):
            cols = rule.get('cols')
            cells = None
            if cols and line.startswith('|') and not SEPARATOR_ROW.match(line.strip()):
                cells = [c.strip() for c in PIPE_SPLIT.split(line.strip().strip('|'))]
            if len(line) > rule['max_line']:
                hint = ''
                if cells:
                    j = max(range(len(cells)), key=lambda x: len(cells[x]))
                    hint = f'；最长单元格第 {j + 1} 列 {len(cells[j])} 字符'
                issues.append(
                    f'{rel}:{lineno}: I1 单行过长（{len(line)} 字符 > {rule["max_line"]}{hint}）；'
                    f'索引行应压缩为短定位信息，避免 grep/Read 一次吐出巨量 token；'
                    f'链接列可运行 --docs --fix')
            if cells is not None:
                if len(cells) != cols:
                    issues.append(
                        f'{rel}:{lineno}: I2 表格列数不符（{len(cells)} != {cols}）；'
                        f'检查是否含未转义的 | 或列结构漂移')
                elif limits:
                    for j, (cell, lim) in enumerate(zip(cells, limits), 1):
                        if len(cell) > lim:
                            issues.append(
                                f'{rel}:{lineno}: I5 第 {j} 列单元格过长（{len(cell)} 字符 > {lim}）；'
                                f'压缩为短摘要或代表链接 + 等N个，细节移入正文/archive'
                                f'（链接列可用 --docs --fix）')
    return issues, warnings, checked


def git_head_text(rel: str) -> str | None:
    """取 HEAD 版本文件文本；不存在或 git 不可用时返回 None。"""
    try:
        out = subprocess.run(
            ['git', 'show', f'HEAD:{rel}'], cwd=ROOT,
            capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.decode('utf-8', errors='replace')


def growth_issues(files: list[Path], use_index: bool = False) -> list[str]:
    """I4：限制单次提交对索引/默认入口的新增体量，逼出正确的分层写入。"""
    issues = []
    for path in files:
        try:
            rel = path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            continue
        rule = doc_rule_for(rel)
        if not rule:
            continue
        if use_index:
            new_text = staged_text(rel)
            if new_text is None:
                continue
        else:
            if not path.is_file():
                continue
            new_text = path.read_text(encoding='utf-8', errors='replace')
        old_text = git_head_text(rel)
        added = len(new_text) - (len(old_text) if old_text is not None else 0)
        max_add = rule.get('max_add', int(rule['max_chars'] * GROWTH_RATIO))
        if added > max_add:
            issues.append(
                f'{rel}: I4 单次增长过大（+{added} 字符 > {max_add}）；'
                f'详细读数写实验 README 或新建 archive 页面，索引只留定位/压缩结论')
    return issues


def budget_report() -> int:
    """打印受管文档容量预算表；存在超限文件时返回 1。"""
    rows = []
    for rule in DOC_RULES:
        for path in sorted(ROOT.glob(rule['glob'])):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if doc_rule_for(rel) is not rule:
                continue  # 先匹配先得，避免同一文件按多条规则重复统计
            size, limit = len(path.read_text(encoding='utf-8', errors='replace')), rule['max_chars']
            pct = size / limit * 100
            state = 'OVER' if size > limit else ('WARN' if pct >= WARN_RATIO * 100 else 'OK')
            rows.append((state, pct, size, limit, rel))
    rows.sort(key=lambda item: (-item[1], item[4]))
    over = 0
    print(f"[hygiene] 文档容量预算（WARN>={WARN_RATIO:.0%}，OVER 不可提交）")
    for state, pct, size, limit, rel in rows:
        over += state == 'OVER'
        print(f'  {state:4s} {pct:5.1f}% {size:7d}/{limit:7d} 剩 {limit - size:7d}  {rel}')
    print(f'[hygiene] 文件 {len(rows)} 个，OVER {over} 个')
    return 1 if over else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--staged', action='store_true',
                        help='检查 git 暂存区新增代码与改动索引（默认）')
    parser.add_argument('--files', nargs='*', default=None, help='显式指定文件')
    parser.add_argument('--all', action='store_true',
                        help='巡检现有 dev/tests 与文档索引（只报告）')
    parser.add_argument('--docs', action='store_true', help='只巡检文档索引/默认入口')
    parser.add_argument('--budget', action='store_true',
                        help='打印受管文档容量预算表（写文档前自查）')
    parser.add_argument('--fix', action='store_true',
                        help='自动压缩超长表格链接列（前 N 个 + 等N个）；--staged 下改工作区后需重新 git add')
    parser.add_argument('--strict', action='store_true', help='--all 下也以非零码退出')
    parser.add_argument('--strict-docs', action='store_true',
                        help='把文档索引 I1/I3/I4/I5 也作为阻断 error（默认仅 warning）')
    args = parser.parse_args(argv)

    if args.budget:
        return budget_report()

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

    if args.fix:
        for path in doc_files:
            if not path.is_file():
                continue
            try:
                rel = path.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                continue
            rule = doc_rule_for(rel)
            if not rule or not rule.get('cols'):
                continue
            text = path.read_text(encoding='utf-8', errors='replace')
            new_text, changes = compact_overlong_links(text, rule)
            if changes:
                path.write_text(new_text, encoding='utf-8')
                for item in changes:
                    print(f'[hygiene][fix] {rel}: {item}')
                if mode == 'staged':
                    print(f'[hygiene][fix] {rel}: 已修改工作区，请重新 git add')

    use_index = mode == 'staged' and not args.fix
    issues, checked = audit(files)
    doc_issues, doc_warnings, doc_checked = audit_docs(doc_files, use_index=use_index)
    if mode in ('staged', 'files'):
        doc_issues += growth_issues(doc_files, use_index=use_index)
    if args.strict_docs:
        issues += doc_issues
    else:
        # I2（表格列数不符）是结构 error；其余文档索引规则仅 warning，不阻断提交。
        for item in doc_issues:
            if ': I2 ' in item:
                issues.append(item)
            else:
                doc_warnings.append(item)
    checked += doc_checked
    for item in doc_warnings:
        print(f'[hygiene][warn] {item}')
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
