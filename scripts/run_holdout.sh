#!/usr/bin/env bash
set -euo pipefail

# 留出整类诊断的交叉验证：逐折构建数据并运行ehealth pipeline。
# 用法: bash scripts/run_holdout.sh [run-tag]
# 常用覆盖:
#   HOLDOUT_DIR=datasets/disease-holdout-<tag>  HOLDOUT_RUN_DIR=runs/holdout-<tag>
#   HOLDOUT_DISEASES="小儿腹泻,哮喘"（缺省为数据集中全部诊断）
#   HOLDOUT_WINDOWS=7  HOLDOUT_SEEDS=42,43,44  GPUS/MAX_WORKERS同主实验
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
[ -f "$CONFIG_FILE" ] && source "$CONFIG_FILE"

RUN_TAG="${1:-$(date '+%Y%m%d-%H%M%S')}"
DATASET="${DATASET:-imcs-v2}"
export DATASET
HOLDOUT_DIR="${HOLDOUT_DIR:-datasets/holdout-${DATASET}-${RUN_TAG}}"
HOLDOUT_RUN_DIR="${HOLDOUT_RUN_DIR:-runs/holdout-${DATASET}-${RUN_TAG}}"
HOLDOUT_WINDOWS="${HOLDOUT_WINDOWS:-7}"
HOLDOUT_RECALLERS="${HOLDOUT_RECALLERS:-bge}"
FOLD_SEEDS="${HOLDOUT_SEEDS:-42,43,44}"
export EXPERIMENT_SEEDS="$FOLD_SEEDS"

echo "===== 1/2生成留出划分 ====="
FOLD_ARGS=(--dataset "$DATASET" --output-dir "$HOLDOUT_DIR")
[ -n "${HOLDOUT_DISEASES:-}" ] && FOLD_ARGS+=(--diseases "$HOLDOUT_DISEASES")
python -m data.prepare_holdout folds "${FOLD_ARGS[@]}"

echo "===== 2/2逐折训练与评测 ====="
for fold_dir in "$HOLDOUT_DIR"/fold-*; do
    fold="$(basename "$fold_dir")"
    echo "--- $fold ---"
    python -m data.prepare_holdout fold-inputs \
        --dataset "$DATASET" --fold-dir "$fold_dir" \
        --windows "$HOLDOUT_WINDOWS" --candidate-recallers "$HOLDOUT_RECALLERS"
    python -m experiments.run \
        --dataset "$DATASET" \
        --experiment-dir "$fold_dir" \
        --run-dir "$HOLDOUT_RUN_DIR/$fold" \
        --backbones ehealth \
        --recallers "$HOLDOUT_RECALLERS" \
        --skip-ner-head-baselines \
        --skip-official-imcs-sr-baselines
    if [ "${NRC_PER_FOLD:-false}" = "true" ]; then
        python -m experiments.run_nrc_ablation \
            --dataset "$DATASET" \
            --experiment-dir "$fold_dir" \
            --run-root "$HOLDOUT_RUN_DIR/$fold" \
            --seeds "$FOLD_SEEDS" --model ehealth --recaller bge \
            --splits official_dev \
            --out-dir "$HOLDOUT_RUN_DIR/$fold/ablation"
    fi
done

echo "===== 留出交叉验证完成: $HOLDOUT_RUN_DIR ====="
