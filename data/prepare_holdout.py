"""留出整类诊断的交叉验证：生成各折的原始划分与pipeline输入。

每一折把一个诊断（疾病）整体留出作评测集：训练池为去重后其余诊断的训练对话，
internal_val按诊断分层从训练池中切出，official_dev仅含被留出诊断的对话。
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from configs.datasets import get_dataset, official_path, train_path, vocab_path
from data.experiment import context_window_radii, deduplicate_train_against_dev
from data.prepare_classification import prepare_classification
from data.prepare_pipeline import prepare_pipeline
from data.process import process_raw


def _read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _digest_ids(records):
    payload = "\n".join(sorted(map(str, records))).encode("utf8")
    return hashlib.sha256(payload).hexdigest()


def diagnosis_counts(data):
    return dict(sorted(Counter(str(row.get("diagnosis", "")).strip() for row in data.values()).items()))


def stratified_carve(data, fraction, seed):
    groups = defaultdict(list)
    for dialogue_id, dialogue in data.items():
        groups[str(dialogue.get("diagnosis", "")).strip()].append(str(dialogue_id))

    rng = random.Random(seed)
    validation_ids = set()
    for diagnosis in sorted(groups):
        ids = sorted(groups[diagnosis])
        rng.shuffle(ids)
        count = round(len(ids) * fraction)
        if len(ids) > 1:
            count = min(max(count, 1), len(ids) - 1)
        validation_ids.update(ids[:count])

    train = {key: value for key, value in data.items() if str(key) not in validation_ids}
    validation = {key: value for key, value in data.items() if str(key) in validation_ids}
    return train, validation


def prepare_diagnosis_folds(output_dir, dataset="imcs-v2", diseases=None,
                            validation_fraction=0.15, split_seed=42):
    spec = get_dataset(dataset)
    train_raw = _read_json(train_path(spec))
    dev_raw = _read_json(official_path(spec))
    deduplicated, removed = deduplicate_train_against_dev(train_raw, dev_raw)

    observed = set(diagnosis_counts(deduplicated)) | set(diagnosis_counts(dev_raw))
    observed.discard("")
    fold_diseases = list(diseases) if diseases else sorted(observed)
    unknown = sorted(set(fold_diseases) - observed)
    if unknown:
        raise ValueError(f"数据集中不存在这些诊断：{unknown}")

    root = Path(output_dir)
    fold_rows = []
    for index, disease in enumerate(fold_diseases, start=1):
        pool = {key: value for key, value in deduplicated.items()
                if str(value.get("diagnosis", "")).strip() != disease}
        train, internal_val = stratified_carve(pool, validation_fraction, split_seed + index - 1)
        test = {key: value for key, value in dev_raw.items()
                if str(value.get("diagnosis", "")).strip() == disease}
        fold_dir = root / f"fold-{index:02d}"
        _write_json(fold_dir / "raw" / "train.json", train)
        _write_json(fold_dir / "raw" / "internal_val.json", internal_val)
        _write_json(fold_dir / "raw" / "official_dev.json", test)
        fold_rows.append({
            "held_out_disease": disease,
            "training_pool_dialogues_before_internal_validation": len(pool),
            "train_dialogues": len(train),
            "internal_val_dialogues": len(internal_val),
            "test_dialogues_from_official_dev": len(test),
            "train_ids_sha256": _digest_ids(train),
            "internal_val_ids_sha256": _digest_ids(internal_val),
            "test_ids_sha256": _digest_ids(test),
        })

    _write_json(root / "split_manifest.json", {
        "dataset": spec.dataset_id,
        "design": "leave-one-diagnosis-out",
        "validation_fraction": validation_fraction,
        "split_seed_base": split_seed,
        "source_train_dialogues": len(train_raw),
        "source_official_dev_dialogues": len(dev_raw),
        "deduplicated_train_dialogues": len(deduplicated),
        "train_duplicates_removed_against_official_dev": len(removed),
        "deduplicated_train_diagnosis_counts": diagnosis_counts(deduplicated),
        "source_official_dev_diagnosis_counts": diagnosis_counts(dev_raw),
        "folds": fold_rows,
    })
    print(f"留出划分已生成 -> {root}（{len(fold_rows)} 折）")
    return root


def prepare_fold_inputs(fold_dir, dataset="imcs-v2", windows=(7,), recallers=("bge",)):
    """为单折生成sr/pipeline/classification/norm输入（不重切分、不跨折共享候选缓存）。"""
    root = Path(fold_dir)
    raw_dir, sr_dir = root / "raw", root / "sr"
    for split in ("train", "internal_val", "official_dev"):
        process_raw(
            "train" if split != "official_dev" else "dev",
            raw_path=str(raw_dir / f"{split}.json"),
            output_path=str(sr_dir / f"{split}.json"),
            dataset=dataset,
        )

    radii = context_window_radii(windows)
    for window, radius in radii.items():
        for split in ("train", "internal_val", "official_dev"):
            input_path = str(sr_dir / f"{split}.json")
            prepare_pipeline("train", input_path=input_path,
                             output_path=str(root / "pipeline" / f"cwl-{window}" / f"{split}.json"),
                             window_size=radius, dataset=dataset)
            prepare_classification("train", input_path=input_path,
                                   output_path=str(root / "classification" / f"cwl-{window}" / f"{split}.json"),
                                   window_size=radius, dataset=dataset)

    from models.norm.retrieval.generate_candidates import generate_candidate_data, generate_sym_norm

    spec = get_dataset(dataset)
    if not Path(vocab_path(spec)).is_file():
        generate_sym_norm(dataset=dataset)
    for recaller in recallers:
        seen = set()
        for split, split_type in (("train", "train"), ("internal_val", "eval"), ("official_dev", "eval")):
            generate_candidate_data(
                str(sr_dir / f"{split}.json"),
                str(root / "norm" / f"{split}.{recaller}.json"),
                split_type, recaller, seen if split == "train" else None,
                dataset=dataset,
            )

    _write_json(root / "manifest.json", {
        "experiment": root.name,
        "dataset": spec.dataset_id,
        "context_windows": list(radii),
        "split_roles": {
            "train": "training pool excluding held-out diagnosis",
            "internal_val": "stratified carve from non-held-out training pool",
            "official_dev": "held-out diagnosis from official development split",
        },
        "candidate_recallers": list(recallers),
    })
    print(f"fold 输入已生成 -> {root}")
    return root


def main():
    parser = argparse.ArgumentParser(description="留出整类诊断的交叉验证数据准备。")
    parser.add_argument("mode", choices=("folds", "fold-inputs"))
    parser.add_argument("--dataset", default="imcs-v2")
    parser.add_argument("--output-dir", help="folds 模式：划分输出根目录")
    parser.add_argument("--diseases", default=None,
                        help="逗号分隔的诊断名；缺省为数据集中出现的全部诊断")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--fold-dir", help="fold-inputs 模式：单个 fold 目录")
    parser.add_argument("--windows", default="7", help="上下文窗口宽度，逗号分隔")
    parser.add_argument("--candidate-recallers", default="bge")
    args = parser.parse_args()

    windows = tuple(int(value) for value in args.windows.split(",") if value.strip())
    recallers = tuple(value.strip() for value in args.candidate_recallers.split(",") if value.strip())
    if args.mode == "folds":
        if not args.output_dir:
            parser.error("folds 模式需要 --output-dir")
        diseases = None if not args.diseases else [v.strip() for v in args.diseases.split(",") if v.strip()]
        prepare_diagnosis_folds(args.output_dir, args.dataset, diseases,
                                args.validation_fraction, args.split_seed)
    else:
        if not args.fold_dir:
            parser.error("fold-inputs 模式需要 --fold-dir")
        prepare_fold_inputs(args.fold_dir, args.dataset, windows, recallers)


if __name__ == "__main__":
    main()
