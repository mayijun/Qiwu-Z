#!/usr/bin/env bash
# C304 通用训练模板：在给定 ckpt 上短训文本 head，dense 残差 vs lowrank 对照。
# 不设默认 run 名/路径；DATA_CONFIG、INIT_FROM、OUT 必须显式提供。
#
# 必填：
#   DATA_CONFIG   training.train 的 --data-config（真实数据 manifest/medium 配置）
#   INIT_FROM     起始 ckpt（旧 lowrank head 会逐位迁移到 delta）
#   OUT           目标 ckpt 路径（存在则拒绝覆盖）
# 常用可覆盖：
#   HEAD_KIND=dense|lowrank（默认 dense）  INIT_CONFIG_FROM（默认 init，继承 INIT_FROM 配方）
#   PRESET  TOKENIZER  SIGLIP2_TEXT_MODEL  STEPS  BATCH  GRAD_ACCUM  LR  SEED
#   LOGDIR  SAVE_EVERY  EXTRA_ARGS  GPU_MAX_MEM_MB  ALLOW_TRAINING_EXISTS  ALLOW_OVERWRITE
#
# 用法：
#   DATA_CONFIG=/root/tf-logs/medium.json INIT_FROM=/root/ckpt/p0h.pt \
#   OUT=/root/ckpt/dense100.pt STEPS=100 bash dev/launch_dense_head.sh
#   HEAD_KIND=lowrank OUT=/root/ckpt/lowrank100.pt ... bash dev/launch_dense_head.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"
jepa_resolve_python "launch_dense_head"
jepa_export_env

: "${DATA_CONFIG:?需要 DATA_CONFIG（training.train --data-config）}"
: "${INIT_FROM:?需要 INIT_FROM（起始 ckpt）}"
: "${OUT:?需要 OUT（目标 ckpt，不存在）}"
jepa_require_file "$DATA_CONFIG" "DATA_CONFIG"
jepa_require_file "$INIT_FROM" "INIT_FROM"

HEAD_KIND="${HEAD_KIND:-dense}"
case "$HEAD_KIND" in
  dense|lowrank) ;;
  *) echo "[launch_dense_head] HEAD_KIND 只支持 dense|lowrank，收到 $HEAD_KIND" >&2; exit 2 ;;
esac
if [[ -e "$OUT" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
  echo "[launch_dense_head] 目标已存在：$OUT（ALLOW_OVERWRITE=1 才覆盖）" >&2
  exit 2
fi
GPU_MAX_MEM_MB="${GPU_MAX_MEM_MB:-2048}"
if command -v nvidia-smi >/dev/null 2>&1; then
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ -n "$used" && "$used" -gt "$GPU_MAX_MEM_MB" && "${ALLOW_TRAINING_EXISTS:-0}" != "1" ]]; then
    echo "[launch_dense_head] GPU 已占用 ${used}MiB > ${GPU_MAX_MEM_MB}MiB，拒绝开跑" >&2
    exit 3
  fi
fi
if pgrep -af "python -m training.train" >/dev/null 2>&1 && [[ "${ALLOW_TRAINING_EXISTS:-0}" != "1" ]]; then
  echo "[launch_dense_head] 已有 training.train 进程在跑，拒绝并发；确认后设 ALLOW_TRAINING_EXISTS=1" >&2
  exit 3
fi

LOGDIR="${LOGDIR:-$(dirname "$OUT")/logs/$(basename "$OUT" .pt)}"
mkdir -p "$LOGDIR" "$(dirname "$OUT")"
STEPS="${STEPS:-100}"; BATCH="${BATCH:-1}"; GRAD_ACCUM="${GRAD_ACCUM:-4}"
SEED="${SEED:-42}"; PRESET="${PRESET:-}"
args=(
  --init-config-from "${INIT_CONFIG_FROM:-init}"
  --data-config "$DATA_CONFIG"
  --init-from "$INIT_FROM"
  --save "$OUT"
  --steps "$STEPS"
  --batch-size "$BATCH"
  --grad-accum "$GRAD_ACCUM"
  --seed "$SEED"
  --logdir "$LOGDIR/tb"
)
[[ -n "$PRESET" ]] && args+=(--preset "$PRESET")
[[ -n "${TOKENIZER:-}" ]] && args+=(--tokenizer "$TOKENIZER")
[[ -n "${SIGLIP2_TEXT_MODEL:-}" ]] && args+=(--siglip2-text-model "$SIGLIP2_TEXT_MODEL")
[[ -n "${LR:-}" ]]          && args+=(--lr "$LR")
[[ -n "${SAVE_EVERY:-}" ]]  && args+=(--save-every "$SAVE_EVERY")
# 唯一变量：dense 残差开关；对照臂保持旧 lowrank(16) 配置。
if [[ "$HEAD_KIND" == "dense" ]]; then
  args+=(--text-head-dense-residual 1)
else
  args+=(--text-head-lowrank-rank 16)
fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra_arr=($EXTRA_ARGS)
  args+=("${extra_arr[@]}")
fi

sha() { sha256sum "$1" | awk '{print $1}'; }
args_json=$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${args[@]}")
cat > "$OUT.meta.json" <<EOF
{"head_kind": "$HEAD_KIND", "preset": "$PRESET", "steps": $STEPS,
 "batch": $BATCH, "grad_accum": $GRAD_ACCUM, "seed": $SEED,
 "init_from": "$INIT_FROM", "data_config": "$DATA_CONFIG", "out": "$OUT",
 "repo": "$REPO", "argv": $args_json,
 "sha256": {"head_geometry.py": "$(sha "$REPO/model/head_geometry.py")",
            "train.py": "$(sha "$REPO/training/train.py")",
            "validate_head_ckpt.py": "$(sha "$REPO/dev/validate_head_ckpt.py")"}}
EOF

cd "$REPO"
echo "[launch_dense_head] kind=$HEAD_KIND preset=$PRESET steps=$STEPS B=$BATCH g=$GRAD_ACCUM"
echo "[launch_dense_head] cmd: $PY -m training.train ${args[*]}"
"$PY" -m training.train "${args[@]}" 2>&1 | tee "$LOGDIR/run.log"
echo "[launch_dense_head] 训练结束，检查 ckpt"
"$PY" dev/validate_head_ckpt.py --ckpt "$OUT" --json-out "$LOGDIR/head_report.json"
echo "[launch_dense_head] 报告：$LOGDIR/head_report.json；日志：$LOGDIR/run.log"
