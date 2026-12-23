#!/usr/bin/env bash
set -euo pipefail

# KNSE对比实验端到端推理脚本（复用主实验NER + 标准化checkpoint）。
# 用法示例：
#   NER_CHECKPOINT=runs/experiment-imcs-v2/checkpoints/ner \
#   NORM_CHECKPOINT=runs/experiment-imcs-v2/checkpoints/normalizer-bge \
#   KNSE_RUN_DIR=runs/knse-ehealth-20260909-120000 \
#   bash knse_baseline/run_inference.sh
# 可用环境变量：
#   EXPERIMENT_DIR实验数据目录（默认datasets/experiment-imcs-v2）
#   MODEL_NAME / RECALLER编码器与召回器（默认ehealth / bge，需与训练时一致）
#   NER_CHECKPOINT主实验NER checkpoint（必填）
#   NORM_CHECKPOINT主实验标准化checkpoint（必填）
#   KNSE_RUN_DIR          KNSE训练输出根目录（含checkpoints/seed-<seed>，必填）
#   KNSE_SEEDS待评测种子（默认42,43,44,45,46）
#   KNSE_SPLIT评测划分：official_dev（默认）或internal_val
#   KNSE_AGGREGATORS对话级聚合规则，逗号分隔（默认max_confidence）
#   KNOWLEDGE_CACHE知识缓存路径（默认knse_baseline/knowledge_cache.json）
#   KNSE_HYPOTHESIS_TERM  hypothesis填充项：norm（默认）或mention
#   GPUS参与推理的GPU编号，逗号分隔（默认1,2,3,4,5）；
#                         种子按轮转方式分配到各卡，每张卡上的种子串行推理，
#                         多卡之间并行；单卡推理设GPUS=0即可

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
if [ -f "$CONFIG_FILE" ]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
fi

DATASET="${DATASET:-imcs-v2}"
export DATASET
# 实验目录默认值由数据集注册表给出，避免脚本里重复维护三套路径
DEFAULT_EXPERIMENT_DIR=$(python -c "from configs.datasets import get_dataset; print(get_dataset('${DATASET}').experiment_dir)")
EXPERIMENT_DIR="${EXPERIMENT_DIR:-$DEFAULT_EXPERIMENT_DIR}"
MODEL_NAME="${MODEL_NAME:-ehealth}"
RECALLER="${RECALLER:-bge}"
KNSE_WINDOW_SIZE="${KNSE_WINDOW_SIZE:-2}"
KNSE_SEEDS="${KNSE_SEEDS:-42,43,44,45,46}"
KNSE_SPLIT="${KNSE_SPLIT:-official_dev}"
KNSE_AGGREGATORS="${KNSE_AGGREGATORS:-max_confidence}"
KNOWLEDGE_CACHE="${KNOWLEDGE_CACHE:-knse_baseline/knowledge_cache.json}"
KNSE_HYPOTHESIS_TERM="${KNSE_HYPOTHESIS_TERM:-norm}"
GPUS="${GPUS:-0,1,2,3}"
CWL=7
case "$KNSE_WINDOW_SIZE" in
    0) CWL=1 ;;
    1) CWL=3 ;;
    2) CWL=5 ;;
    3) CWL=7 ;;
    *) echo "非法KNSE_WINDOW_SIZE：$KNSE_WINDOW_SIZE（支持0/1/2/3）" >&2; exit 1 ;;
esac

for var in NER_CHECKPOINT NORM_CHECKPOINT KNSE_RUN_DIR; do
    if [ -z "${!var:-}" ]; then
        echo "缺少必填环境变量：$var（用法见脚本头部注释）" >&2
        exit 1
    fi
done

INPUT="$EXPERIMENT_DIR/pipeline/cwl-$CWL/$KNSE_SPLIT.json"
LABELS="$EXPERIMENT_DIR/raw/$KNSE_SPLIT.json"
LOCAL_LABELS="$EXPERIMENT_DIR/sr/$KNSE_SPLIT.json"
if [ ! -f "$INPUT" ]; then
    echo "输入文件不存在：$INPUT" >&2
    exit 1
fi
if [ ! -f "$LABELS" ]; then
    echo "对话级标签不存在：$LABELS" >&2
    exit 1
fi

echo "===== KNSE端到端推理：split=$KNSE_SPLIT, model=$MODEL_NAME, recaller=$RECALLER, GPU $GPUS ====="

# 首次运行时串行预生成BGE语料向量缓存（多进程并行启动会竞态写sym_norm.npy）
CORPUS=$(python -c "from configs.datasets import get_dataset; print(get_dataset('${DATASET}').corpus_name)")
NPY_PATH=$(python -c "import os; from configs.model_config import DATA_DIR; print(os.path.join(DATA_DIR, 'norm', '${CORPUS}.npy'))")
if [ ! -f "$NPY_PATH" ]; then
    echo "===== 预生成BGE语料向量缓存（仅首次）：$NPY_PATH ====="
    python -c "from embeddings.bge import BGE; b = BGE(use_cuda=False); b.encode_corpus_embeddings('${CORPUS}')"
fi

mkdir -p "$KNSE_RUN_DIR/logs"

# 可评测的种子：checkpoint已存在
EVAL_SEEDS=()
for SEED in ${KNSE_SEEDS//,/ }; do
    if [ -f "$KNSE_RUN_DIR/checkpoints/seed-$SEED/pytorch_model.bin" ]; then
        EVAL_SEEDS+=("$SEED")
    else
        echo "跳过seed-$SEED：$KNSE_RUN_DIR/checkpoints/seed-$SEED不存在" >&2
    fi
done
if [ "${#EVAL_SEEDS[@]}" -eq 0 ]; then
    echo "没有任何可评测的种子checkpoint" >&2
    exit 1
fi

# 种子按轮转分配到各卡：每张卡一个worker，卡内串行、卡间并行
read -r -a GPU_ARRAY <<< "${GPUS//,/ }"
if [ "${#GPU_ARRAY[@]}" -eq 0 ]; then
    echo "GPUS为空" >&2; exit 1
fi
declare -A GPU_SEEDS
IDX=0
for SEED in "${EVAL_SEEDS[@]}"; do
    CARD=${GPU_ARRAY[$((IDX % ${#GPU_ARRAY[@]}))]}
    GPU_SEEDS[$CARD]="${GPU_SEEDS[$CARD]:-} $SEED"
    IDX=$((IDX + 1))
done

WORKER_PIDS=()
for CARD in "${!GPU_SEEDS[@]}"; do
    (
        for SEED in ${GPU_SEEDS[$CARD]}; do
            echo "[GPU $CARD] seed-$SEED推理开始：$(date '+%H:%M:%S')"
            CUDA_VISIBLE_DEVICES="$CARD" \
            python knse_baseline/inference.py \
                --input "$INPUT" \
                --labels "$LABELS" \
                --local-labels "$LOCAL_LABELS" \
                --output-dir "$KNSE_RUN_DIR/eval/seed-$SEED" \
                --run-name "knse-${MODEL_NAME}-${RECALLER}-seed-${SEED}" \
                --model "$MODEL_NAME" \
                --recaller "$RECALLER" \
                --aggregators "$KNSE_AGGREGATORS" \
                --ner-checkpoint "$NER_CHECKPOINT" \
                --norm-checkpoint "$NORM_CHECKPOINT" \
                --knse-checkpoint "$KNSE_RUN_DIR/checkpoints/seed-$SEED" \
                --knowledge-cache "$KNOWLEDGE_CACHE" \
                --hypothesis-term "$KNSE_HYPOTHESIS_TERM" \
                --dataset "$DATASET" \
                > "$KNSE_RUN_DIR/logs/eval-seed-$SEED.log" 2>&1 \
                || echo "[GPU $CARD] seed-$SEED推理失败（继续后续种子），日志：$KNSE_RUN_DIR/logs/eval-seed-$SEED.log"
            echo "[GPU $CARD] seed-$SEED推理结束：$(date '+%H:%M:%S')"
        done
    ) &
    WORKER_PIDS+=($!)
done

FAIL=0
for PID in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
    wait "$PID" || FAIL=1
done
for SEED in "${EVAL_SEEDS[@]}"; do
    if ! ls "$KNSE_RUN_DIR/eval/seed-$SEED"/metrics_*.json >/dev/null 2>&1; then
        echo "seed-$SEED推理失败（无metrics输出），日志：$KNSE_RUN_DIR/logs/eval-seed-$SEED.log" >&2
        FAIL=1
    fi
done
[ "$FAIL" = "0" ] || exit 1

echo "===== 推理完成：$KNSE_RUN_DIR/eval ====="

# 自动生成结果报告（REPORT=0可关闭）：单一JSON汇总
if [ "${REPORT:-1}" != "0" ]; then
    echo "===== 生成结果报告 ====="
    python knse_baseline/report.py \
        --run-dir "$KNSE_RUN_DIR" \
        --seeds "$KNSE_SEEDS" \
        --aggregators "$KNSE_AGGREGATORS"
fi
