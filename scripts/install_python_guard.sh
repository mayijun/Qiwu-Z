#!/usr/bin/env bash
# 把启动期内存护栏注入本机 python（项目 venv + 用户 site-packages），幂等。
#
# 安装后任何走这些解释器的 python 进程启动即获得 RLIMIT_AS 上限与
# oom_score_adj=500，超限只抛 MemoryError 并被内核优先回收，不再触发整机
# 全局 OOM、连带清退 Trae 及其全部 agent 会话。
#
# 不走 sitecustomize.py：/usr/lib/python*/sitecustomize.py 已存在并会抢先占位。
# 改用 .pth 注入（site 启动期执行 import），项目文件以软链形式落地。
#
# 用法：bash scripts/install_python_guard.sh [--venv-only]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/scripts/jepa_mem_guard.py"
PTH="zz_jepa_mem_guard.pth"

install_into() {  # $1=解释器路径 $2=site-packages
    local py=$1 site=$2
    [ -x "$py" ] || { echo "[guard] 跳过：$py 不存在" >&2; return 0; }
    case "$site" in
        "$HOME"/*) ;;
        *) echo "[guard] 跳过 $site：不在家目录内，不写系统路径" >&2; return 0 ;;
    esac
    mkdir -p "$site"
    ln -sfn "$SRC" "$site/jepa_mem_guard.py"
    printf 'import jepa_mem_guard\n' > "$site/$PTH"
    echo "[guard] 已注入 $site（jepa_mem_guard.py + $PTH）"
}

VENV_PY="$ROOT/.venv/bin/python"
if [ -x "$VENV_PY" ]; then
    install_into "$VENV_PY" "$("$VENV_PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"
fi

if [ "${1:-}" != "--venv-only" ]; then
    SYS_PY=$(command -v python3 || true)
    if [ -n "$SYS_PY" ]; then
        install_into "$SYS_PY" "$("$SYS_PY" -m site --user-site)"
    fi
fi

echo "[guard] 自检（下一行应出现 max= / jepa-guard-<pid>）："
JEPA_MEM_GUARD_VERBOSE=1 "$VENV_PY" -c 'print("[guard] ok")'
