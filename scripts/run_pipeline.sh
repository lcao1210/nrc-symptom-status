#!/usr/bin/env bash
set -euo pipefail

# 主实验：构建不可变数据目录，训练三种编码器pipeline与各基线，输出跨种子汇总。
# 用法: bash scripts/run_pipeline.sh [run-tag]
# 常用覆盖（环境变量）:
#   DATASET=imcs-v2|cmdd     EXPERIMENT_SEEDS=42,43,44,45,46
#   BACKBONES=bert,medbert,ehealth  RECALLERS=bge,bm25  RUN_ABLATIONS=true
#   CONTEXT_WINDOWS=1,3,5,7  CONTEXT_MAX_CHARS=254  CLASSIFIER_MAX_LENGTH=256
#   GPUS=0,1,2,3  PARALLEL=true  MAX_WORKERS=0  SKIP_VISUALIZATION=false
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
[ -f "$CONFIG_FILE" ] && source "$CONFIG_FILE"

RUN_TAG="${1:-$(date '+%Y%m%d-%H%M%S')}"
DATASET="${DATASET:-imcs-v2}"
export DATASET
EXPERIMENT_DIR="${EXPERIMENT_DIR:-datasets/experiment-${DATASET}-${RUN_TAG}}"
RUN_DIR="${RUN_DIR:-runs/${DATASET}-${RUN_TAG}}"
BACKBONES="${BACKBONES:-bert,medbert,ehealth}"
RECALLERS="${RECALLERS:-bge}"
CONTEXT_WINDOWS="${CONTEXT_WINDOWS:-1,3,5,7}"
LOG_FILE="${LOG_FILE:-$RUN_DIR/pipeline.log}"

mkdir -p "$RUN_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONUTF8="${PYTHONUTF8:-1}"

echo "===== 主实验开始$(date '+%Y-%m-%dT%H:%M:%S%z') ====="
echo "dataset=$DATASET experiment=$EXPERIMENT_DIR run=$RUN_DIR"
echo "backbones=$BACKBONES recallers=$RECALLERS windows=$CONTEXT_WINDOWS"
echo "context_chars=${CONTEXT_MAX_CHARS:-254} clf_max_length=${CLASSIFIER_MAX_LENGTH:-256}"

if [ "${PREPARE_DATA:-true}" = "true" ]; then
    echo "===== 1/2构建实验数据 ====="
    python -m data.experiment \
        --dataset "$DATASET" \
        --experiment-dir "$EXPERIMENT_DIR" \
        --context-windows "$CONTEXT_WINDOWS" \
        --validation-fraction "${VALIDATION_FRACTION:-0.15}" \
        --split-seed "${SPLIT_SEED:-42}" \
        --candidate-recallers "$RECALLERS"
fi

echo "===== 2/2运行实验 ====="
RUN_ARGS=(
    --dataset "$DATASET"
    --experiment-dir "$EXPERIMENT_DIR"
    --run-dir "$RUN_DIR"
    --backbones "$BACKBONES"
    --recallers "$RECALLERS"
    --bootstrap-repetitions "${BOOTSTRAP_REPETITIONS:-10000}"
)
[ "${RUN_ABLATIONS:-false}" = "true" ] && RUN_ARGS+=(--run-ablations)
[ "${RUN_SKIP_NER_HEAD_BASELINES:-false}" = "true" ] && RUN_ARGS+=(--skip-ner-head-baselines)
[ "${RUN_SKIP_OFFICIAL_BASELINES:-false}" = "true" ] && RUN_ARGS+=(--skip-official-imcs-sr-baselines)
if [ "${PARALLEL:-false}" = "true" ]; then
    RUN_ARGS+=(--parallel --gpus "${GPUS:-0}" --max-workers "${MAX_WORKERS:-0}")
fi

python -m experiments.run "${RUN_ARGS[@]}"

echo "===== 主实验完成: $RUN_DIR ====="
