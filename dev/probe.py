#!/usr/bin/env python
"""统一探针入口：新探针优先做成这里的子命令，而不是新增顶层 dev/probe_*.py。

用法::

    .venv/bin/python dev/probe.py --list
    .venv/bin/python dev/probe.py supply <ckpt> <manifest> --output s.json
    .venv/bin/python dev/probe.py pooled_geometry --features f.pt --output g.json

设计约束（见 AGENTS.md「dev/ 目录通用化约束」）：

* 兼容层：``dev/probe.py <name> ...`` 会转发到既有的 ``dev/probe_<name>.py``，
  原脚本路径继续可用，历史命令与 experiments/ 记录不受影响；
* 收敛层：新探针在本文件内用 ``@command("name")`` 注册 ``run(argv)`` 函数，
  共享 ``dev/common/`` 原语，不再新增顶层文件；
* 一次性分析（绑定某个实验编号、某个 run、某个一次性特征导出）不进入这里，
  写 ``/tmp/<task>/`` 或 ``experiments/<date>_<slug>/scripts/``；
* 准入校验：``python scripts/check_repo_hygiene.py --staged``（pre-commit 执行）。

新增子命令示例::

    @command("my_probe")
    def _my_probe(argv=None):
        ap = argparse.ArgumentParser(prog="dev/probe.py my_probe")
        ap.add_argument("--features", required=True)
        ap.add_argument("--output", required=True)
        args = ap.parse_args(argv)
        ...
        return 0
"""
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMMANDS: dict[str, callable] = {}


def command(name: str):
    """把一个 run(argv) 函数注册为 probe.py 的子命令。"""
    def register(fn):
        COMMANDS[name] = fn
        return fn
    return register


def legacy_modules() -> dict[str, Path]:
    """``dev/probe_<name>.py`` 形式的既有探针，作为兼容层自动发现。"""
    found = {}
    for path in sorted((ROOT / 'dev').glob('probe_*.py')):
        found[path.stem[len('probe_'):]] = path
    return found


def _summary(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8', errors='replace'))) or ''
    except SyntaxError:
        return '(语法错误)'
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line[:88]
    return '(无 docstring)'


def _run_legacy(name: str, path: Path, argv: list[str]) -> int:
    module = importlib.import_module(f'dev.{path.stem}')
    entry = getattr(module, 'main', None)
    if entry is None:
        print(f"[probe] {path.name} 没有 main()，无法通过统一入口调用", file=sys.stderr)
        return 2
    takes_argv = bool(inspect.signature(entry).parameters)
    if takes_argv:
        result = entry(argv)
    else:
        # 旧脚本按 sys.argv 解析：临时替换成它期望的命令行形状。
        saved = sys.argv
        try:
            sys.argv = [f'dev/{path.name}', *argv]
            result = entry()
        finally:
            sys.argv = saved
    return 0 if result is None else int(result)


def list_commands() -> int:
    print('内置子命令（dev/probe.py 内注册）:')
    if COMMANDS:
        for name in sorted(COMMANDS):
            doc = (COMMANDS[name].__doc__ or '').strip().splitlines()
            print(f'  {name:32s} {doc[0][:70] if doc else ""}')
    else:
        print('  (空：新探针用 @command 注册)')
    legacy = legacy_modules()
    print(f'\n兼容层：dev/probe_<name>.py（{len(legacy)} 个，逐步收敛为内置子命令）:')
    for name, path in legacy.items():
        print(f'  {name:32s} {_summary(path)}')
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    if argv[0] == '--list':
        return list_commands()

    name, rest = argv[0], argv[1:]
    if name in COMMANDS:
        result = COMMANDS[name](rest)
        return 0 if result is None else int(result)
    legacy = legacy_modules()
    if name in legacy:
        return _run_legacy(name, legacy[name], rest)

    print(f"未知探针子命令: {name}", file=sys.stderr)
    close = [n for n in list(COMMANDS) + list(legacy) if name in n or n in name]
    if close:
        print(f"相近子命令: {', '.join(sorted(close)[:6])}", file=sys.stderr)
    print('用 --list 查看全部；新探针请在本文件用 @command 注册', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
