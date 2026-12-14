#!/usr/bin/env bash
# 安装本仓库的 git 钩子：pre-commit 上执行 dev/、tests/ 准入硬闸门。
#
#   bash scripts/install_git_hooks.sh
#
# 钩子只在新增文件上生效（git diff --cached --diff-filter=A），历史文件不受影响。
# 紧急情况可用 `git commit --no-verify` 绕过，但必须在提交信息里说明原因。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK="$ROOT/.git/hooks/pre-commit"

if [[ ! -d "$ROOT/.git" ]]; then
    echo "[hooks] 不是 git 仓库：$ROOT" >&2
    exit 1
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="$(command -v python3)"
fi

cat > "$HOOK" <<'EOF'
#!/usr/bin/env bash
# 由 scripts/install_git_hooks.sh 生成：dev/ 与 tests/ 准入硬闸门。
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="$(command -v python3)"
fi
exec "$PY" "$ROOT/scripts/check_repo_hygiene.py" --staged
EOF

chmod +x "$HOOK"
echo "[hooks] 已安装 pre-commit: $HOOK"
echo "[hooks] 使用解释器: $PY"
