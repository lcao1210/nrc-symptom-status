#!/usr/bin/env bash
set -euo pipefail

# Prompted LLM对照基准（OpenAI兼容接口）。
# 用法: LLM_API_URL=... LLM_API_KEY=... bash scripts/run_llm.sh [run-tag]
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

CONFIG_FILE="${CONFIG_FILE:-configs/experiment.env}"
[ -f "$CONFIG_FILE" ] && source "$CONFIG_FILE"

# 未配置文件时的兜底默认值（与configs/experiment.env.example一致）。
: "${LLM_MODEL:=Qwen/Qwen2.5-32B-Instruct}" "${LLM_STRATEGIES:=zero_shot,few_shot,cot,cot_few_shot}"
: "${LLM_TEMPERATURE:=0.2}" "${LLM_MAX_RETRIES:=2}" "${LLM_RETRY_DELAY:=1}"
: "${LLM_RATE_LIMIT_DELAY:=60}" "${LLM_MAX_RETRY_DELAY:=300}" "${LLM_MAX_TOKENS:=2048}"
: "${LLM_OUTPUT_MODE:=compact}" "${LLM_API_URL:=}" "${LLM_API_KEY:=}"
: "${LLM_TEST_LIMIT:=}" "${LLM_SERVED_MODEL_REVISION:=}" "${LLM_INFERENCE_BACKEND:=}"
: "${LLM_OFFICIAL_DEVELOPMENT_ROLE:=}" "${LLM_RESUME:=false}"

RUN_TAG="${1:-$(date '+%Y%m%d-%H%M%S')}"
DATASET="${DATASET:-imcs-v2}"
export DATASET
# 缺省的评测集与映射表按DATASET从注册表推导，显式设置仍然优先。
DEFAULT_OFFICIAL_PATH=$(python -c "from configs.datasets import get_dataset, official_path; print(official_path(get_dataset('${DATASET}')))")
DEFAULT_MAPPING_PATH=$(python -c "from configs.datasets import get_dataset, mappings_path; print(mappings_path(get_dataset('${DATASET}')))")
LLM_TEST_PATH="${LLM_TEST_PATH:-$DEFAULT_OFFICIAL_PATH}"
LLM_LABELS_PATH="${LLM_LABELS_PATH:-$LLM_TEST_PATH}"
LLM_MAPPING_PATH="${LLM_MAPPING_PATH:-$DEFAULT_MAPPING_PATH}"
: "${LLM_RESPONSE_FORMAT:=json_schema}"
export LLM_MAX_RETRIES LLM_RETRY_DELAY LLM_RATE_LIMIT_DELAY LLM_MAX_RETRY_DELAY LLM_MAX_TOKENS LLM_RESPONSE_FORMAT LLM_OUTPUT_MODE
LLM_RESULT_DIR="${LLM_RESULT_DIR:-runs/llm-${RUN_TAG}}"
LLM_REPORT_DIR="${LLM_REPORT_DIR:-${LLM_RESULT_DIR}/llm_report}"
LLM_LOG_FILE="${LLM_LOG_FILE:-${LLM_RESULT_DIR}.log}"

if [ -z "$LLM_API_URL" ]; then
    echo "LLM_API_URL must be set." >&2
    exit 2
fi
if [ -z "$LLM_API_KEY" ]; then
    echo "LLM_API_KEY must be set." >&2
    exit 2
fi
if [ -z "$LLM_MODEL" ]; then
    echo "LLM_MODEL cannot be empty." >&2
    exit 2
fi
if [ -n "$LLM_TEST_LIMIT" ] && ! [[ "$LLM_TEST_LIMIT" =~ ^[1-9][0-9]*$ ]]; then
    echo "LLM_TEST_LIMIT must be a positive integer." >&2
    exit 2
fi
if [ ! -f "$LLM_TEST_PATH" ]; then
    echo "LLM test data not found: $LLM_TEST_PATH" >&2
    exit 1
fi
if [ ! -f "$LLM_LABELS_PATH" ]; then
    echo "LLM labels not found: $LLM_LABELS_PATH" >&2
    exit 1
fi
if [ ! -f "$LLM_MAPPING_PATH" ]; then
    echo "Mapping file not found: $LLM_MAPPING_PATH" >&2
    exit 1
fi
mkdir -p "$LLM_RESULT_DIR" "$(dirname "$LLM_LOG_FILE")"
exec > >(tee -a "$LLM_LOG_FILE") 2>&1

echo "===== prompted LLM benchmark started: $(date '+%Y-%m-%dT%H:%M:%S%z') ====="
echo "dataset=$DATASET"
echo "test data=$LLM_TEST_PATH"
echo "labels=$LLM_LABELS_PATH"
echo "result directory=$LLM_RESULT_DIR"
echo "model=$LLM_MODEL"
echo "strategies=$LLM_STRATEGIES temperature=$LLM_TEMPERATURE"
echo "development role=$LLM_OFFICIAL_DEVELOPMENT_ROLE"
echo "output mode=$LLM_OUTPUT_MODE"
echo "max retries=$LLM_MAX_RETRIES (total attempts=$((LLM_MAX_RETRIES + 1))) retry delay=${LLM_RETRY_DELAY}s"
echo "rate-limit retry delay=${LLM_RATE_LIMIT_DELAY}s (maximum ${LLM_MAX_RETRY_DELAY}s)"
echo "max tokens=$LLM_MAX_TOKENS response format=$LLM_RESPONSE_FORMAT (COT uses none for the reasoning prefix)"
if [ -n "$LLM_TEST_LIMIT" ]; then
    echo "test limit=$LLM_TEST_LIMIT"
fi
echo "API key configured (not printed)"

LLM_ARGS=(
    --dataset "$DATASET"
    --test-path "$LLM_TEST_PATH"
    --labels-path "$LLM_LABELS_PATH"
    --mapping-path "$LLM_MAPPING_PATH"
    --api-url "$LLM_API_URL"
    --api-key "$LLM_API_KEY"
    --model "$LLM_MODEL"
    --strategies "$LLM_STRATEGIES"
    --temperature "$LLM_TEMPERATURE"
    --result-dir "$LLM_RESULT_DIR"
)
if [ -n "$LLM_TEST_LIMIT" ]; then
    LLM_ARGS+=(--test-limit "$LLM_TEST_LIMIT")
fi
if [ -n "$LLM_SERVED_MODEL_REVISION" ]; then
    LLM_ARGS+=(--served-model-revision "$LLM_SERVED_MODEL_REVISION")
fi
if [ -n "$LLM_INFERENCE_BACKEND" ]; then
    LLM_ARGS+=(--inference-backend "$LLM_INFERENCE_BACKEND")
fi
if [ -n "$LLM_OFFICIAL_DEVELOPMENT_ROLE" ]; then
    LLM_ARGS+=(--official-development-role "$LLM_OFFICIAL_DEVELOPMENT_ROLE")
fi
if [ "$LLM_RESUME" = "true" ]; then
    LLM_ARGS+=(--resume)
fi

python -m experiments.llm_benchmark "${LLM_ARGS[@]}"
python -m experiments.llm_report \
    --llm-summary "$LLM_RESULT_DIR/llm_summary.json" \
    --output-dir "$LLM_REPORT_DIR"

echo "===== prompted LLM benchmark finished: $(date '+%Y-%m-%dT%H:%M:%S%z') ====="
echo "LLM report=$LLM_REPORT_DIR/llm_report.md"
