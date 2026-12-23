import os

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.environ.get("CONFIG_FILE", os.path.join(BASE_DIR, "configs", "experiment.env"))
if not os.path.isabs(ENV_PATH):
    ENV_PATH = os.path.join(BASE_DIR, ENV_PATH)
load_dotenv(ENV_PATH)

MODELS_BASE_DIR = os.environ.get("MODELS_BASE_DIR", os.path.join(BASE_DIR, "models_local"))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "datasets"))
DEFAULT_SEEDS = tuple(
    int(value.strip())
    for value in os.environ.get("EXPERIMENT_SEEDS", "42,43,44,45,46").split(",")
    if value.strip()
)
MODEL_PATHS = {
    "bert": os.environ.get("BERT_MODEL_PATH", os.path.join(MODELS_BASE_DIR, "bertwwmext_base_chinese")),
    "medbert": os.environ.get("MEDBERT_MODEL_PATH", os.path.join(MODELS_BASE_DIR, "medbert-base-wwm-chinese")),
    "ehealth": os.environ.get("EHEALTH_MODEL_PATH", os.path.join(MODELS_BASE_DIR, "ehealth")),
}

BGE_MODEL_PATH = os.environ.get("BGE_MODEL_PATH", os.path.join(MODELS_BASE_DIR, "bge-base-zh"))
BGE_RERANKER_MODEL_PATH = os.environ.get("BGE_RERANKER_MODEL_PATH", os.path.join(MODELS_BASE_DIR, "bge-reranker-base"))


def get_model_path(model_name):
    if model_name not in MODEL_PATHS:
        raise ValueError(f"不支持的编码器：{model_name}。可选值：{', '.join(MODEL_PATHS)}")
    path = MODEL_PATHS[model_name]
    if not os.path.exists(path):
        raise FileNotFoundError(f"编码器目录不存在：{path}。请设置对应的 *_MODEL_PATH 环境变量。")
    return path


class NERHparams:
    data_name = "SR"
    ent2id = {"sym": 0}
    ent_cls_num = 1
    batch_size = 32
    max_len = 200
    lr = 6e-5
    epochs = 3
    warm_up_ratio = 0.1
    grad_step = 8
    eval_step = 500


class SequenceNERHparams:
    batch_size = 32
    max_length = 200
    lr = 3e-5
    epochs = 3


class NormRetrievalHparams:
    batch_size = 48
    max_length = 64
    lr = 3e-5
    epochs = 2
    eval_step = 500


class ClassificationHparams:
    # 较大的上下文窗口（如cwl-9/cwl-11）需要CLASSIFIER_* 环境变量覆盖：
    # 用小micro-batch加梯度累积来控制峰值显存。
    batch_size = int(os.environ.get("CLASSIFIER_BATCH_SIZE", "32"))
    lr = 3e-5
    epochs = 3
    num_labels = 3
    max_length = int(os.environ.get("CLASSIFIER_MAX_LENGTH", "256"))
    eval_step = 300
    grad_accum_steps = int(os.environ.get("CLASSIFIER_GRAD_ACCUM", "1"))
    eval_batch_size = int(os.environ.get("CLASSIFIER_EVAL_BATCH_SIZE", "32"))


class PipelineHparams:
    ner_max_length = 200
    norm_max_length = 64
    clf_max_length = int(os.environ.get("CLASSIFIER_MAX_LENGTH", "256"))
    clf_num_labels = 3
    recaller_top_k = 40
    reranker_top_k = 20
    # NRC解码器默认值。刻意设小，让解码器能复用现有checkpoint，
    # 不必引入大模型。候选池规模与旧的贪心解码器保持相当。
    # ``0``表示保留全部阳性NER span，实际拒识率由null节点控制。
    ner_top_k = 0
