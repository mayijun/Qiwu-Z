#!/usr/bin/env bash
# 会话级 OOM 保护（幂等）：给用户会话加硬上限、解除 oomd 的整会话击杀、
# 把桌面/编辑器降为低优先牺牲对象，同时保留"护栏接管的 python 最先被回收"。
#
# 背景（2026-12-15 两次事故）：
#   1) 全机内存耗尽触发 global OOM，内核按 oom_score_adj 挑中了 trae-cn；
#   2) 加 soft 上限后 PSI 冲高，systemd-oomd 按"压力>50% 持续 20s"杀了整个
#      app scope，桌面随之退出。
# 因此这里只保留硬上限（超过后由内核在本 cgroup 内按优先级选牺牲者），
# 并把 oomd 对本会话的判定降为 auto（不再作为击杀候选）。
#
# 用法：
#   sudo bash scripts/install_oom_guard.sh          # 应用（需要 root）
#   bash scripts/install_oom_guard.sh --check       # 只看当前状态，不写任何东西
# 可调环境变量：
#   JEPA_SESSION_MAX_GB=24      会话硬上限，0=不设
#   JEPA_SESSION_HIGH_GB=       会话软阈值，留空=infinity（不提前节流，推荐）
#   JEPA_SESSION_OOM_ADJ=-500   桌面/会话进程的 oom_score_adj
#   JEPA_SESSION_OOMD_POLICY=auto  oomd 对本会话的策略，只接受 auto|kill
set -euo pipefail

MAX_GB=${JEPA_SESSION_MAX_GB:-24}
HIGH_GB=${JEPA_SESSION_HIGH_GB:-}
OOM_ADJ=${JEPA_SESSION_OOM_ADJ:--500}
OOMD_POLICY=${JEPA_SESSION_OOMD_POLICY:-auto}
DROPIN=/etc/systemd/system/user@.service.d/oom.conf

CHECK=0
UID_TARGET=""
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK=1 ;;
        --uid) UID_TARGET=${2:?--uid 需要参数}; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "未知参数：$1（可用：--check / --uid N）" >&2; exit 2 ;;
    esac
    shift
done

case "$OOMD_POLICY" in
    auto|kill) ;;
    *) echo "JEPA_SESSION_OOMD_POLICY 只接受 auto|kill，收到：$OOMD_POLICY" >&2; exit 2 ;;
esac

if [ -z "$UID_TARGET" ]; then
    if [ "$(id -u)" -eq 0 ]; then
        UID_TARGET=${SUDO_UID:-${PKEXEC_UID:-}}
        [ -n "$UID_TARGET" ] || { echo "以 root 运行但判断不出目标用户，请用 --uid 指定" >&2; exit 2; }
    else
        UID_TARGET=$(id -u)
    fi
fi
UNIT="user@${UID_TARGET}.service"

show_state() {
    systemctl show "$UNIT" -p MemoryHigh -p MemoryMax -p ManagedOOMMemoryPressure \
        -p ManagedOOMSwap 2>/dev/null | sed 's/^/  /' || true
    if [ -f "$DROPIN" ]; then
        echo "  drop-in $DROPIN:"
        sed 's/^/    /' "$DROPIN"
    else
        echo "  drop-in $DROPIN: 不存在"
    fi
    local p
    for p in $(pgrep -u "$UID_TARGET" -x gnome-shell 2>/dev/null || true) \
             $(pgrep -u "$UID_TARGET" -x trae-cn 2>/dev/null | head -3 || true); do
        printf '  %-12s pid=%-8s adj=%s\n' "$(cat "/proc/$p/comm" 2>/dev/null)" \
            "$p" "$(cat "/proc/$p/oom_score_adj" 2>/dev/null)"
    done
}

if [ "$CHECK" -eq 1 ]; then
    echo "[oom] $UNIT 当前状态："
    show_state
    exit 0
fi

if [ "$(id -u)" -ne 0 ]; then
    if [ -t 0 ] && command -v sudo >/dev/null 2>&1; then
        exec sudo -E bash "$0" "${ORIG_ARGS[@]}"
    fi
    echo "需要 root：sudo bash $0，或在桌面会话里 pkexec bash $0" >&2
    exit 2
fi

# 上限不能把整机吃干净，留至少 15% 给系统与页缓存。
TOTAL_KB=$(awk '/^MemTotal:/{print $2}' /proc/meminfo)
if [ "$MAX_GB" != "0" ] && [ $((MAX_GB * 1048576)) -gt $((TOTAL_KB * 85 / 100)) ]; then
    echo "[oom] 警告：MemoryMax=${MAX_GB}G 超过物理内存的 85%，系统可能没有余量" >&2
fi

if [ "$MAX_GB" != "0" ]; then
    systemctl set-property "$UNIT" MemoryMax="${MAX_GB}G"
    echo "[oom] $UNIT MemoryMax=${MAX_GB}G"
fi
if [ -n "$HIGH_GB" ]; then
    systemctl set-property "$UNIT" MemoryHigh="${HIGH_GB}G"
    echo "[oom] $UNIT MemoryHigh=${HIGH_GB}G（会提前节流，可能推高 PSI 并被 oomd 盯上）"
else
    systemctl set-property "$UNIT" MemoryHigh=infinity
    echo "[oom] $UNIT MemoryHigh=infinity（只在硬上限触发 cgroup 内 OOM）"
fi

NEW_DROPIN="[Service]
OOMScoreAdjust=${OOM_ADJ}
ManagedOOMMemoryPressure=${OOMD_POLICY}"
mkdir -p "$(dirname "$DROPIN")"
if [ ! -f "$DROPIN" ] || [ "$(cat "$DROPIN")" != "$NEW_DROPIN" ]; then
    printf '%s\n' "$NEW_DROPIN" > "$DROPIN"
    systemctl daemon-reload
    echo "[oom] 已写入 $DROPIN 并 daemon-reload"
else
    echo "[oom] $DROPIN 已是最新，跳过"
fi

# 运行期把会话进程降到低优先级；python（含护栏接管的）一律不碰，
# 它们的 oom_score_adj=500 由 jepa_mem_guard 负责，必须保持最先被回收。
apply_adj() {
    local pid=$1 cur
    [ -r "/proc/$pid/oom_score_adj" ] || return 1
    case "$(cat "/proc/$pid/comm" 2>/dev/null)" in python*) return 1 ;; esac
    grep -q 'jepa-guard-' "/proc/$pid/cgroup" 2>/dev/null && return 1
    cur=$(cat "/proc/$pid/oom_score_adj" 2>/dev/null) || return 1
    [ "$cur" -le "$OOM_ADJ" ] && return 1
    printf '%s' "$OOM_ADJ" > "/proc/$pid/oom_score_adj" 2>/dev/null || return 1
}

changed=0 scanned=0
for d in /proc/[0-9]*; do
    pid=${d#/proc/}
    [ "$pid" = "$$" ] && continue
    [ "$(stat -c %u "$d" 2>/dev/null || echo -1)" = "$UID_TARGET" ] || continue
    scanned=$((scanned + 1))
    apply_adj "$pid" && changed=$((changed + 1)) || true
done
echo "[oom] 扫描 $scanned 个会话进程，$changed 个降为 adj=${OOM_ADJ}（python 未动）"

echo "[oom] 生效状态："
show_state
echo "[oom] 提示：脚本的执行顺序是 python(500) → 普通会话进程(${OOM_ADJ}) → 桌面/编辑器(${OOM_ADJ})，"
echo "[oom]       新进程从 user manager / gnome-shell 继承 ${OOM_ADJ}。"
