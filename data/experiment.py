"""构建一次运行使用的不可变实验数据目录（划分、上下文、候选缓存）。"""

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

from configs.datasets import (
    add_dataset_argument,
    check_vocab_coverage,
    get_dataset,
    internal_val_source_path,
    mappings_path,
    official_path,
    train_path,
)
from data.prepare_ablation import prepare_ablation
from data.prepare_classification import build_context, prepare_classification
from data.prepare_pipeline import prepare_pipeline
from data.process import process_raw


VARIANTS = {
    "context_norm": (True, True),
    "context_nonorm": (True, False),
    "nocontext_norm": (False, True),
    "nocontext_nonorm": (False, False),
}
DEFAULT_CONTEXT_WINDOWS = (1, 3, 5, 7)


def context_window_radii(windows):
    """将奇数上下文窗口宽度映射为每侧turn半径，例如9 -> 4。"""
    result = {}
    for width in windows:
        width = int(width)
        if width < 1 or width % 2 == 0:
            raise ValueError(f"上下文窗口宽度必须是正奇数，收到 {width}")
        result[width] = (width - 1) // 2
    return result


def _read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_dialogue_signature(dialogue):
    """为跨划分重复检测生成经空白归一化的对话签名。"""
    turns = []
    for turn in dialogue["dialogue"]:
        speaker = unicodedata.normalize("NFKC", str(turn["speaker"]))
        sentence = unicodedata.normalize("NFKC", str(turn["sentence"]))
        speaker = re.sub(r"\s+", " ", speaker).strip()
        sentence = re.sub(r"\s+", " ", sentence).strip()
        turns.append(f"{speaker}\t{sentence}")
    return "\n".join(turns)


def deduplicate_train_against_dev(train_data, dev_data):
    dev_signatures = {canonical_dialogue_signature(value): key for key, value in dev_data.items()}
    removed = []
    retained = {}
    for key, value in train_data.items():
        signature = canonical_dialogue_signature(value)
        if signature in dev_signatures:
            removed.append({"train_id": key, "dev_id": dev_signatures[signature],
                            "signature_sha256": hashlib.sha256(signature.encode("utf8")).hexdigest()})
        else:
            retained[key] = value
    return retained, removed


def split_dialogues(data, validation_fraction, seed):
    dialogue_ids = sorted(data)
    rng = random.Random(seed)
    rng.shuffle(dialogue_ids)
    n_validation = max(1, round(len(dialogue_ids) * validation_fraction))
    validation_ids = set(dialogue_ids[:n_validation])
    train = {key: value for key, value in data.items() if key not in validation_ids}
    validation = {key: value for key, value in data.items() if key in validation_ids}
    return train, validation, sorted(validation_ids)


def select_train_fraction(data, fraction, seed):
    if not 0 < fraction <= 1:
        raise ValueError("--train-fraction 必须位于 (0, 1] 区间内")
    if fraction == 1:
        return data

    dialogue_ids = sorted(data)
    rng = random.Random(seed)
    rng.shuffle(dialogue_ids)
    selected_count = max(1, round(len(dialogue_ids) * fraction))
    selected_ids = set(dialogue_ids[:selected_count])
    return {key: value for key, value in data.items() if key in selected_ids}


def select_dialogue_limit(data, limit, seed):
    """确定性地选取对话级子集；0表示保留完整划分。"""
    if limit < 0:
        raise ValueError("--official-dialogue-limit 必须为 0 或正整数")
    dialogue_ids = sorted(data)
    if limit == 0 or limit >= len(dialogue_ids):
        return data, dialogue_ids

    rng = random.Random(seed)
    rng.shuffle(dialogue_ids)
    selected_ids = sorted(dialogue_ids[:limit])
    return {key: data[key] for key in selected_ids}, selected_ids


def prepare_experiment_data(experiment_dir=None, validation_fraction=0.15, split_seed=42, build_candidates=True,
                             train_fraction=1.0, official_dialogue_limit=0, build_ablation_data=True,
                             candidate_recallers=("bge", "bm25"), dataset=None,
                             context_windows=DEFAULT_CONTEXT_WINDOWS):
    windows = context_window_radii(context_windows)
    spec = get_dataset(dataset)
    experiment_root = Path(experiment_dir or spec.experiment_dir)
    raw_train_path = train_path(spec)
    raw_internal_path = internal_val_source_path(spec)
    raw_official_path = official_path(spec)
    raw_train = _read_json(raw_train_path)
    raw_internal = _read_json(raw_internal_path) if not spec.carve_internal_val else None
    raw_official = _read_json(raw_official_path)
    official_dev_data, official_dev_ids = select_dialogue_limit(raw_official, official_dialogue_limit, split_seed)

    symptom_to_id = _read_json(mappings_path(spec))[0]
    check_vocab_coverage(raw_train, symptom_to_id, spec, "训练集")
    check_vocab_coverage(raw_official, symptom_to_id, spec, "官方评测集")
    if raw_internal is not None:
        check_vocab_coverage(raw_internal, symptom_to_id, spec, "官方开发集")

    if spec.deduplicate:
        deduplicated_train, removed = deduplicate_train_against_dev(raw_train, raw_official)
    else:
        deduplicated_train, removed = raw_train, []
    selected_train = select_train_fraction(deduplicated_train, train_fraction, split_seed)
    if spec.carve_internal_val:
        train_data, internal_val_data, internal_val_ids = split_dialogues(
            selected_train, validation_fraction, split_seed
        )
    else:
        train_data = selected_train
        internal_val_data = raw_internal
        internal_val_ids = sorted(internal_val_data)

    raw_dir = experiment_root / "raw"
    sr_dir = experiment_root / "sr"
    pipeline_dir = experiment_root / "pipeline"
    classification_dir = experiment_root / "classification"
    ablation_dir = experiment_root / "ablation"
    norm_dir = experiment_root / "norm"

    train_raw = raw_dir / "train_dedup.json"
    internal_raw = raw_dir / "internal_val.json"
    official_raw = raw_dir / "official_dev.json"
    _write_json(train_raw, train_data)
    _write_json(internal_raw, internal_val_data)
    _write_json(official_raw, official_dev_data)

    sr_train = sr_dir / "train.json"
    sr_internal = sr_dir / "internal_val.json"
    sr_official = sr_dir / "official_dev.json"
    process_raw("train", raw_path=str(train_raw), output_path=str(sr_train))
    process_raw("train", raw_path=str(internal_raw), output_path=str(sr_internal))
    process_raw("dev", raw_path=str(official_raw), output_path=str(sr_official))

    for cwl, radius in windows.items():
        for split, sr_path in (("train", sr_train), ("internal_val", sr_internal), ("official_dev", sr_official)):
            prepare_pipeline("train", input_path=str(sr_path), output_path=str(pipeline_dir / f"cwl-{cwl}" / f"{split}.json"), window_size=radius)
            prepare_classification("train", input_path=str(sr_path), output_path=str(classification_dir / f"cwl-{cwl}" / f"{split}.json"), window_size=radius)

        if build_ablation_data:
            for variant, (has_context, has_norm) in VARIANTS.items():
                for split, sr_path in (("train", sr_train), ("internal_val", sr_internal), ("official_dev", sr_official)):
                    prepare_ablation(
                        "train", has_context, has_norm, input_path=str(sr_path),
                        output_path=str(ablation_dir / f"cwl-{cwl}" / variant / f"{split}.json"), window_size=radius,
                    )

    if build_candidates:
        from models.norm.retrieval.generate_candidates import generate_candidate_data, generate_sym_norm

        generate_sym_norm(dataset=spec.dataset_id)
        for recaller in candidate_recallers:
            seen = set()
            generate_candidate_data(str(sr_train), str(norm_dir / f"train.{recaller}.json"), "train", recaller, seen,
                                    dataset=spec.dataset_id)
            generate_candidate_data(str(sr_internal), str(norm_dir / f"internal_val.{recaller}.json"), "eval", recaller,
                                    dataset=spec.dataset_id)
            generate_candidate_data(str(sr_official), str(norm_dir / f"official_dev.{recaller}.json"), "eval", recaller,
                                    dataset=spec.dataset_id)

    source_files = {"train": raw_train_path, "official_dev": raw_official_path}
    source_sha256 = {"train": _file_hash(raw_train_path), "official_dev": _file_hash(raw_official_path)}
    if raw_internal is not None:
        source_files["internal_val_source"] = raw_internal_path
        source_sha256["internal_val_source"] = _file_hash(raw_internal_path)
    manifest = {
        "experiment": experiment_root.name,
        "dataset": spec.dataset_id,
        "split_seed": split_seed,
        "validation_fraction": validation_fraction if spec.carve_internal_val else None,
        "train_fraction": train_fraction,
        "context_windows": list(windows),
        "context_max_chars": int(os.environ.get("CONTEXT_MAX_CHARS", "254")),
        "source_files": source_files,
        "source_sha256": source_sha256,
        "split_roles": {
            "train_dedup": "internal training split",
            "internal_val": "carved from train" if spec.carve_internal_val else "official dev split",
            "official_dev": f"official {spec.official_source} split, final evaluation",
        },
        "train_deduplication": spec.deduplicate,
        "symptom_vocabulary_size": len(symptom_to_id),
        "counts": {
            "source_train_dialogues": len(raw_train),
            "removed_train_duplicates": len(removed),
            "deduplicated_train_dialogues": len(deduplicated_train),
            "selected_train_dialogues": len(selected_train),
            "internal_train_dialogues": len(train_data),
            "internal_validation_dialogues": len(internal_val_data),
            "official_development_dialogues": len(official_dev_data),
            "official_development_source_dialogues": len(raw_official),
        },
        "removed_exact_duplicates": removed,
        "internal_validation_ids": internal_val_ids,
        "official_development_ids": official_dev_ids,
        "official_development_dialogue_limit": official_dialogue_limit,
        "official_development_is_subset": len(official_dev_data) != len(raw_official),
        "official_development_role": (
            "debug subset only" if len(official_dev_data) != len(raw_official) else "final evaluation only"
        ),
        "build_ablation_data": build_ablation_data,
        "candidate_recallers": list(candidate_recallers) if build_candidates else [],
    }
    _write_json(experiment_root / "manifest.json", manifest)
    print(f"实验数据已生成 -> {experiment_root}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="构建一次运行使用的不可变实验数据目录。")
    add_dataset_argument(parser)
    parser.add_argument("--experiment-dir", default=None,
                        help="缺省时按数据集取默认目录")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="去重后训练对话的保留比例")
    parser.add_argument("--official-dialogue-limit", type=int, default=0,
                        help="按固定规则抽取官方评测集对话数；0 表示保留完整划分")
    parser.add_argument("--skip-candidates", action="store_true")
    parser.add_argument("--skip-ablation-data", action="store_true",
                        help="不运行消融实验时，跳过消融数据生成")
    parser.add_argument("--candidate-recallers", default="bge,bm25",
                        help="候选召回器，多个用逗号分隔；仅支持 bge、bm25")
    parser.add_argument("--context-windows", default="1,3,5,7",
                        help="状态分类上下文窗口宽度（正奇数，逗号分隔）；上下文长度预算用环境变量 CONTEXT_MAX_CHARS 控制")
    args = parser.parse_args()
    spec = get_dataset(args.dataset)
    if spec.carve_internal_val and not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction 必须位于 0 和 1 之间")
    candidate_recallers = tuple(value.strip() for value in args.candidate_recallers.split(",") if value.strip())
    if not args.skip_candidates and not candidate_recallers:
        raise ValueError("除非设置 --skip-candidates，否则 --candidate-recallers 不能为空")
    if set(candidate_recallers) - {"bge", "bm25"}:
        raise ValueError("--candidate-recallers 仅支持：bge、bm25")
    prepare_experiment_data(
        args.experiment_dir,
        args.validation_fraction,
        args.split_seed,
        not args.skip_candidates,
        args.train_fraction,
        args.official_dialogue_limit,
        build_ablation_data=not args.skip_ablation_data,
        candidate_recallers=candidate_recallers,
        dataset=args.dataset,
        context_windows=tuple(int(value) for value in args.context_windows.split(",")),
    )


if __name__ == "__main__":
    main()
