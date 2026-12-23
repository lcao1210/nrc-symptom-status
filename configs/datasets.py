"""两个数据集的路径与划分口径注册表。

datasets/raw是IMCS-V2的既有目录名，未改名；CMDD占一个带后缀的目录，由
datasets/raw_cmdd/convert_cmdd_to_v2_format.py从其原始发布包生成，字段格式与IMCS-V2一致。

划分口径的差别集中在这里，不散落到各调用点：
  * IMCS-V2：训练集按对话签名去重后切出internal_val，官方dev作最终评测。
  * CMDD：使用官方train/dev/test，不切分也不去重，官方dev作internal_val，官方test作最终评测。
"""

import os
from dataclasses import dataclass

from configs.model_config import BASE_DIR, DATA_DIR


# 没有显式传 --dataset的入口（如靠环境变量启动的训练脚本）从DATASET取默认值。
DEFAULT_DATASET = os.environ.get("DATASET") or "imcs-v2"
DATASET_CHOICES = ("imcs-v2", "cmdd")


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    raw_dir: str
    prefix: str
    prompt_label: str
    corpus_name: str
    sr_prefix: str
    symptom_count: int
    deduplicate: bool
    carve_internal_val: bool
    train_source: str
    internal_val_source: str
    official_source: str
    experiment_dir: str
    run_dir: str


DATASETS = {
    "imcs-v2": DatasetSpec(
        dataset_id="imcs-v2",
        raw_dir=os.path.join(DATA_DIR, "raw"),
        prefix="IMCS-V2_",
        prompt_label="IMCS-V2",
        corpus_name="sym_norm",
        sr_prefix="IMCS-SR",
        symptom_count=444,
        deduplicate=True,
        carve_internal_val=True,
        train_source="train",
        internal_val_source="dev",
        official_source="dev",
        experiment_dir=os.path.join(DATA_DIR, "experiment-imcs-v2"),
        run_dir=os.path.join(BASE_DIR, "runs", "experiment-imcs-v2"),
    ),
    "cmdd": DatasetSpec(
        dataset_id="cmdd",
        raw_dir=os.path.join(DATA_DIR, "raw_cmdd"),
        prefix="IMCS-CMDD_",
        prompt_label="CMDD",
        corpus_name="sym_norm_cmdd",
        sr_prefix="CMDD-SR",
        symptom_count=160,
        deduplicate=False,
        carve_internal_val=False,
        train_source="train",
        internal_val_source="dev",
        official_source="test",
        experiment_dir=os.path.join(DATA_DIR, "experiment-cmdd"),
        run_dir=os.path.join(BASE_DIR, "runs", "experiment-cmdd"),
    ),
}


def get_dataset(name=None):
    """解析数据集标识：显式参数优先，其次DATASET环境变量，最后默认数据集。

    环境变量在调用时读取，因此编排脚本只要设置DATASET，子进程与同一进程内的
    各模块都会落到同一个数据集，不必把dataset一路透传下去。
    """
    dataset = name or os.environ.get("DATASET") or DEFAULT_DATASET
    if dataset not in DATASETS:
        raise ValueError(f"未知的数据集：{dataset}。可选值：{', '.join(DATASET_CHOICES)}")
    return DATASETS[dataset]


def raw_split_path(spec, source):
    return os.path.join(spec.raw_dir, f"{spec.prefix}{source}.json")


def train_path(spec):
    return raw_split_path(spec, spec.train_source)


def internal_val_source_path(spec):
    return raw_split_path(spec, spec.internal_val_source)


def official_path(spec):
    return raw_split_path(spec, spec.official_source)


def mappings_path(spec):
    return os.path.join(spec.raw_dir, "mappings.json")


def sr_path(spec, mode, output_dir=None):
    return os.path.join(output_dir or DATA_DIR, "sr", f"{spec.sr_prefix}_{mode}.json")


def vocab_path(spec):
    return os.path.join(DATA_DIR, "norm", f"{spec.corpus_name}.txt")


def add_dataset_argument(parser, default=None):
    parser.add_argument(
        "--dataset", choices=DATASET_CHOICES, default=default or get_dataset().dataset_id,
        help="数据集标识：imcs-v2 为主实验，cmdd 作为第二语料，各自独立训练一套模型；"
             "缺省值取 DATASET 环境变量，未设置时为 imcs-v2",
    )


def symptom_names(payload):
    """取原始对话字典或sr句子记录里的全部症状名。"""
    records = payload.values() if isinstance(payload, dict) else payload
    for record in records:
        for turn in record.get("dialogue", [record]):
            for name in turn.get("symptom_norm") or []:
                yield name


def check_vocab_coverage(payload, symptom_to_id, spec, context):
    """拦住"--dataset与数据目录错配"：这类错误会静默丢掉标注，所以按错误处理。"""
    missing = sorted({name for name in symptom_names(payload) if name not in symptom_to_id})
    if missing:
        raise ValueError(
            f"数据集 {spec.dataset_id} 的 {context} 有 {len(missing)} 个症状名不在 "
            f"{mappings_path(spec)} 中，例如 {missing[:5]}。请核对 --dataset 与传入的数据文件是否匹配。"
        )
