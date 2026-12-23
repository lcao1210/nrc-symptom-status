#!/usr/bin/env bash
set -euo pipefail

# NRC解码对照：复用主实验各阶段checkpoint，在候选缓存上对比
# greedy / NRC（可选阈值基线），并给出配对bootstrap检验。
# 用法: bash scripts/run_nrc.sh [run-tag]   # run-tag对应run_pipeline.sh的目录
# 常用覆盖:
#   RUN_DIR=runs/<主实验目录>  EXPERIMENT_DIR=datasets/experiment-<...>
#   NRC_MODEL=ehealth  NRC_RECALLER=bge  NRC_CONTEXT_WINDOW=7
#   NRC_SPLITS=internal_val,official_dev  NRC_VARIANTS="greedy,nrc"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
[ -f "$CONFIG_FILE" ] && source "$CONFIG_FILE"

RUN_TAG="${1:-$(date '+%Y%m%d-%H%M%S')}"
DATASET="${DATASET:-imcs-v2}"
export DATASET
RUN_DIR="${RUN_DIR:-runs/${DATASET}-${RUN_TAG}}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-datasets/experiment-${DATASET}-${RUN_TAG}}"
NRC_MODEL="${NRC_MODEL:-ehealth}"
NRC_RECALLER="${NRC_RECALLER:-bge}"
NRC_CONTEXT_WINDOW="${NRC_CONTEXT_WINDOW:-7}"
NRC_SPLITS="${NRC_SPLITS:-internal_val,official_dev}"
NRC_VARIANTS="${NRC_VARIANTS:-greedy,nrc}"
NRC_SEEDS="${NRC_SEEDS:-${EXPERIMENT_SEEDS:-42,43,44,45,46}}"
OUT_DIR="${NRC_OUT_DIR:-$RUN_DIR/ablation}"

if [ ! -d "$RUN_DIR/pipelines/$NRC_MODEL" ]; then
    echo "未找到$RUN_DIR/pipelines/$NRC_MODEL：请先运行scripts/run_pipeline.sh，或显式设置RUN_DIR。" >&2
    exit 1
fi

echo "===== NRC解码对照开始 ====="
python -m experiments.run_nrc_ablation \
    --dataset "$DATASET" \
    --experiment-dir "$EXPERIMENT_DIR" \
    --run-root "$RUN_DIR" \
    --seeds "$NRC_SEEDS" \
    --model "$NRC_MODEL" \
    --recaller "$NRC_RECALLER" \
    --context-window "$NRC_CONTEXT_WINDOW" \
    --splits "$NRC_SPLITS" \
    --variants "$NRC_VARIANTS" \
    --out-dir "$OUT_DIR" \
    --bootstrap "${NRC_BOOTSTRAP:-10000}"

echo "===== NRC对照完成 ====="
echo "报告: $OUT_DIR/ablation_report.json"
echo "候选缓存: $OUT_DIR/cache（同一模型/窗口可共享，二次运行去掉 --rebuild-cache即复用）"
