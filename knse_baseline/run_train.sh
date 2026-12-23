#!/usr/bin/env bash
set -euo pipefail

# KNSE对比实验训练脚本。
# 用法（在refactored项目根目录或任意位置执行均可）：
#   bash knse_baseline/run_train.sh
# 可用环境变量：
#   EXPERIMENT_DIR实验数据目录（默认datasets/knse-exp-<时间戳>；sr数据缺失时
#                         自动从datasets/raw生成，划分参数与scripts/run_pipeline.sh
#                         一致；也可以指向已有的正式实验目录直接复用）
#   MODEL_NAME编码器（默认ehealth，与主实验管线一致；可选bert/medbert）
#   KNSE_RUN_DIR输出根目录（默认runs/knse-<MODEL>-<时间戳>）
#   KNSE_SEEDS种子列表（默认42,43,44,45,46，与正式实验一致）
#   GPUS参与训练的GPU编号，逗号分隔（默认1,2,3,4,5）；
#                         种子按轮转方式分配到各卡，每张卡上的种子串行训练，
#                         多卡之间并行；单卡训练设GPUS=0即可
#   KNOWLEDGE_CACHE症状知识缓存（默认knse_baseline/knowledge_cache.json；
#                         文件不存在时按空知识训练，等价KNSE原文w/o knowledge设置）
#   KNSE_WINDOW_SIZE上下文半径（默认2，对应KNSE原文4.1节的5轮窗口cwl-5；
#                         设3即7轮cwl-7，长度预算自动随之放大）
#   KNSE_DATA_DIR三元组数据输出目录（默认 <EXPERIMENT_DIR>/knse/cwl-<窗口>；
#                         想与实验目录隔离时显式指定，如datasets/knse-baseline/cwl-5）
#   KNSE_PREPARE_DATA     1=强制重建三元组数据（sr数据已存在时拒绝覆盖，与nrc
#                         的PREPARE_DATA保护一致）；0/未设置=缺失时自动重建（默认）
#   KNSE_SPLIT_SEED / KNSE_VALIDATION_FRACTION / KNSE_TRAIN_FRACTION /
#   KNSE_OFFICIAL_DIALOGUE_LIMIT数据划分参数（默认42 / 0.15 / 1.0 / 0，与
#                         正式实验一致；仅在自动生成实验数据时生效）
#   KNSE_BATCH_SIZE微批次大小（默认16，2080 Ti 11GB实测安全值；原文单卡可设64）
#   KNSE_GRAD_ACCUM梯度累积步数（默认4，16x4=原文有效batch 64）
#   KNSE_AMP              1=混合精度（默认，省约一半激活显存）；0=全精度
#   其余KNSE_* 超参数见knse_baseline/model.py的KnseHparams（默认与KNSE原文一致：
#   lr=1e-5, epochs=20, soft prompt a=10/b=5,知识最大长度64）

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
if [ -f "$CONFIG_FILE" ]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
fi

EXPERIMENT_DIR="${EXPERIMENT_DIR:-datasets/knse-exp-$(date '+%Y%m%d-%H%M%S')}"
MODEL_NAME="${MODEL_NAME:-ehealth}"
KNSE_WINDOW_SIZE="${KNSE_WINDOW_SIZE:-2}"
KNSE_SEEDS="${KNSE_SEEDS:-${EXPERIMENT_SEEDS:-42,43,44,45,46}}"
KNSE_RUN_DIR="${KNSE_RUN_DIR:-runs/knse-${MODEL_NAME}-$(date '+%Y%m%d-%H%M%S')}"
DATASET="${DATASET:-imcs-v2}"
export DATASET
KNOWLEDGE_SUFFIX=""
if [ "$DATASET" != "imcs-v2" ]; then KNOWLEDGE_SUFFIX="_$DATASET"; fi
KNOWLEDGE_CACHE="${KNOWLEDGE_CACHE:-knse_baseline/knowledge_cache$KNOWLEDGE_SUFFIX.json}"
KNSE_PREPARE_DATA="${KNSE_PREPARE_DATA:-0}"
GPUS="${GPUS:-1,2,3,4,5}"

# 显存优化默认值（11GB卡实测安全：16x4=原文有效batch 64 + 混合精度）
export KNSE_BATCH_SIZE="${KNSE_BATCH_SIZE:-16}"
export KNSE_GRAD_ACCUM="${KNSE_GRAD_ACCUM:-4}"
export KNSE_AMP="${KNSE_AMP:-1}"

# 半径 -> 窗口命名，与data/experiment.py的CONTEXT_WINDOWS一致
case "$KNSE_WINDOW_SIZE" in
    0) CWL=1 ;;
    1) CWL=3 ;;
    2) CWL=5 ;;
    3) CWL=7 ;;
    *) echo "非法KNSE_WINDOW_SIZE：$KNSE_WINDOW_SIZE（支持0/1/2/3）" >&2; exit 1 ;;
esac

# 长度预算随窗口大小自动推导（每轮50 token，原文4.3节）：
# turns=2r+1；premise<=turns*50+(turns-1)；总长=premise+[CLS][SEP]+hyp(<=49)+knowledge(<=65)，封顶BERT 512。
# 例：r=2 -> turns=5, premise<=254, length<=370；r=3 -> turns=7, premise<=356, length<=472。
# 均可用环境变量KNSE_MAX_TURNS / KNSE_MAX_PREMISE / KNSE_MAX_LENGTH显式覆盖。
KNSE_MAX_TURNS="${KNSE_MAX_TURNS:-$((2 * KNSE_WINDOW_SIZE + 1))}"
KNSE_MAX_PREMISE="${KNSE_MAX_PREMISE:-$((KNSE_MAX_TURNS * 50 + KNSE_MAX_TURNS - 1))}"
KNSE_MAX_LENGTH="${KNSE_MAX_LENGTH:-$((KNSE_MAX_PREMISE + 2 + 49 + 65))}"
if [ "$KNSE_MAX_LENGTH" -gt 512 ]; then KNSE_MAX_LENGTH=512; fi
export KNSE_MAX_TURNS KNSE_MAX_PREMISE KNSE_MAX_LENGTH

# 与scripts/run_pipeline.sh一致的数据划分默认值
KNSE_SPLIT_SEED="${KNSE_SPLIT_SEED:-42}"
KNSE_VALIDATION_FRACTION="${KNSE_VALIDATION_FRACTION:-0.15}"
KNSE_TRAIN_FRACTION="${KNSE_TRAIN_FRACTION:-1.0}"
KNSE_OFFICIAL_DIALOGUE_LIMIT="${KNSE_OFFICIAL_DIALOGUE_LIMIT:-0}"

SR_TRAIN="$EXPERIMENT_DIR/sr/train.json"
if [ "$KNSE_PREPARE_DATA" = "1" ] && [ -f "$SR_TRAIN" ]; then
    echo "KNSE_PREPARE_DATA=1但实验数据已存在，拒绝覆盖：$SR_TRAIN" >&2
    echo "复用现有数据请去掉KNSE_PREPARE_DATA=1（三元组缺失时会自动重建）。" >&2
    exit 1
fi
if [ ! -f "$SR_TRAIN" ] || [ ! -f "$EXPERIMENT_DIR/sr/internal_val.json" ]; then
    echo "===== 0. 从raw生成实验数据 -> $EXPERIMENT_DIR ====="
    python -m data.experiment \
        --experiment-dir "$EXPERIMENT_DIR" \
        --validation-fraction "$KNSE_VALIDATION_FRACTION" \
        --split-seed "$KNSE_SPLIT_SEED" \
        --train-fraction "$KNSE_TRAIN_FRACTION" \
        --official-dialogue-limit "$KNSE_OFFICIAL_DIALOGUE_LIMIT" \
        --skip-candidates --skip-ablation-data
fi

KNSE_DIR="${KNSE_DATA_DIR:-$EXPERIMENT_DIR/knse/cwl-$CWL}"
if [ "$KNSE_PREPARE_DATA" = "1" ] || [ ! -f "$KNSE_DIR/train.json" ] || [ ! -f "$KNSE_DIR/internal_val.json" ]; then
    echo "===== 1. 构建KNSE三元组数据 -> $KNSE_DIR ====="
    python knse_baseline/prepare_knse.py --experiment-dir "$EXPERIMENT_DIR" \
        --window-size "$KNSE_WINDOW_SIZE" --output-dir "$KNSE_DIR"
fi
if [ ! -f "$KNSE_DIR/train.json" ]; then
    echo "三元组数据缺失：$KNSE_DIR/train.json" >&2
    echo "实验数据（sr/*.json）生成失败，请检查上方步骤0的日志。" >&2
    exit 1
fi

if [ -f "$KNOWLEDGE_CACHE" ]; then
    echo "===== 2. 知识缓存：$KNOWLEDGE_CACHE ====="
else
    echo "===== 2. 未找到知识缓存（$KNOWLEDGE_CACHE），按空知识训练（等价w/o knowledge）====="
    echo "    可先运行python knse_baseline/build_knowledge.py生成缓存以启用完整KNSE。"
fi

echo "===== 3. 训练KNSE：模型$MODEL_NAME，种子$KNSE_SEEDS，GPU $GPUS ====="
mkdir -p "$KNSE_RUN_DIR/logs"

# 种子按轮转分配到各卡：每张卡一个worker，卡内串行、卡间并行
read -r -a GPU_ARRAY <<< "${GPUS//,/ }"
if [ "${#GPU_ARRAY[@]}" -eq 0 ]; then
    echo "GPUS为空" >&2; exit 1
fi
declare -A GPU_SEEDS
IDX=0
for SEED in ${KNSE_SEEDS//,/ }; do
    CARD=${GPU_ARRAY[$((IDX % ${#GPU_ARRAY[@]}))]}
    GPU_SEEDS[$CARD]="${GPU_SEEDS[$CARD]:-} $SEED"
    IDX=$((IDX + 1))
done

WORKER_PIDS=()
for CARD in "${!GPU_SEEDS[@]}"; do
    (
        for SEED in ${GPU_SEEDS[$CARD]}; do
            echo "[GPU $CARD] seed-$SEED开始：$(date '+%H:%M:%S')"
            CHECKPOINT_DIR="$KNSE_RUN_DIR/checkpoints/seed-$SEED" \
            SEED="$SEED" \
            MODEL_NAME="$MODEL_NAME" \
            TRAIN_PATH="$KNSE_DIR/train.json" \
            VAL_PATH="$KNSE_DIR/internal_val.json" \
            KNOWLEDGE_CACHE="$KNOWLEDGE_CACHE" \
            CUDA_VISIBLE_DEVICES="$CARD" \
            python knse_baseline/train.py > "$KNSE_RUN_DIR/logs/seed-$SEED.log" 2>&1 \
                || echo "[GPU $CARD] seed-$SEED训练失败（继续后续种子），日志：$KNSE_RUN_DIR/logs/seed-$SEED.log"
            echo "[GPU $CARD] seed-$SEED结束：$(date '+%H:%M:%S')"
        done
    ) &
    WORKER_PIDS+=($!)
done

FAIL=0
for PID in ${WORKER_PIDS[@]+"${WORKER_PIDS[@]}"}; do
    wait "$PID" || FAIL=1
done
for SEED in ${KNSE_SEEDS//,/ }; do
    if [ ! -f "$KNSE_RUN_DIR/checkpoints/seed-$SEED/pytorch_model.bin" ]; then
        echo "seed-$SEED训练失败，日志：$KNSE_RUN_DIR/logs/seed-$SEED.log" >&2
        FAIL=1
    fi
done
[ "$FAIL" = "0" ] || exit 1

echo "===== 训练完成 ====="
echo "checkpoint根目录：$KNSE_RUN_DIR/checkpoints"
echo "推理请运行："
echo "  NER_CHECKPOINT=<主实验NER checkpoint> NORM_CHECKPOINT=<主实验标准化checkpoint> \\"
echo "  KNSE_RUN_DIR=$KNSE_RUN_DIR bash knse_baseline/run_inference.sh"
