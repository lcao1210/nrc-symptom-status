"""只重训状态分类器：在更宽的上下文窗口（如cwl-9/cwl-11）上做对比。

NER与标准化组件与上下文宽度无关，直接复用已有实验目录；本模块只按
classification/cwl-* 数据训练分类器并做内部/官方评测。宽窗口请把
CLASSIFIER_MAX_LENGTH=512、CONTEXT_MAX_CHARS=500等环境变量与
data.experiment的 --context-windows 9,11一起设置（见scripts/README.md）。
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from configs.datasets import get_dataset
from experiments.run import (SEEDS, read_json, run_status_evaluation, seed_environment,
                             run_module, summarize_values, write_json)


def train_window_seed(experiment_dir, run_dir, window, seed, commands):
    root = run_dir / "status-classifier" / f"cwl-{window}" / f"seed-{seed:04d}"
    checkpoint = root / "checkpoint"
    classification_dir = experiment_dir / "classification" / f"cwl-{window}"
    environment = seed_environment(seed, os.environ.get("MODEL_NAME", "ehealth"))
    environment.update({
        "TRAIN_PATH": str(classification_dir / "train.json"),
        "VAL_PATH": str(classification_dir / "internal_val.json"),
        "CHECKPOINT_DIR": str(checkpoint),
    })
    run_module("models.classification.train", environment, commands)
    internal_metrics = root / "results" / "internal_val.json"
    official_metrics = root / "results" / "official_dev.json"
    run_status_evaluation(environment, checkpoint, classification_dir / "internal_val.json",
                          internal_metrics, commands)
    run_status_evaluation(environment, checkpoint, classification_dir / "official_dev.json",
                          official_metrics, commands)
    return {
        "checkpoint": str(checkpoint),
        "internal_macro_f1": read_json(internal_metrics)["macro_f1"],
        "official_macro_f1": read_json(official_metrics)["macro_f1"],
    }


def main():
    parser = argparse.ArgumentParser(description="只重训状态分类器并汇总宽窗口对比。")
    parser.add_argument("--dataset", default="imcs-v2")
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--windows", default="9,11", help="逗号分隔的上下文窗口宽度，需已生成对应 classification 数据")
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args()

    spec = get_dataset(args.dataset)
    os.environ["DATASET"] = spec.dataset_id
    experiment_dir, run_dir = Path(args.experiment_dir), Path(args.run_dir)
    windows = tuple(int(value) for value in args.windows.split(",") if value.strip())
    for window in windows:
        for split in ("train", "internal_val", "official_dev"):
            required = experiment_dir / "classification" / f"cwl-{window}" / f"{split}.json"
            if not required.is_file():
                raise FileNotFoundError(f"缺少分类数据输入：{required}（请先用这些窗口运行 data.experiment）")

    commands = []
    results = {}
    tasks = [(window, seed) for window in windows for seed in SEEDS]
    if args.max_workers > 1:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            records = list(executor.map(lambda task: train_window_seed(
                experiment_dir, run_dir, task[0], task[1], commands), tasks))
    else:
        records = [train_window_seed(experiment_dir, run_dir, window, seed, commands)
                   for window, seed in tasks]
    for (window, seed), record in zip(tasks, records):
        results.setdefault(str(window), {})[str(seed)] = record
    for window in windows:
        seeds = results[str(window)]
        results[str(window)] = {
            "by_seed": seeds,
            "internal_macro_f1": summarize_values([s["internal_macro_f1"] for s in seeds.values()]),
            "official_macro_f1": summarize_values([s["official_macro_f1"] for s in seeds.values()]),
        }
    summary_path = run_dir / "extended_context_classifier_summary.json"
    write_json(summary_path, {
        "dataset": spec.dataset_id,
        "trained_component": "status classifier",
        "context_windows": list(windows),
        "context_character_budget": int(os.environ.get("CONTEXT_MAX_CHARS", "254")),
        "tokenizer_max_length": int(os.environ.get("CLASSIFIER_MAX_LENGTH", "256")),
        "seeds": list(SEEDS),
        "results": results,
        "commands": commands,
    })
    means = {window: results[window]["official_macro_f1"]["mean"] for window in map(str, windows)}
    print(f"已写出 {summary_path}")
    print("官方开发集 macro-F1 均值：" + "，".join(f"cwl-{w}={v}" for w, v in means.items()))


if __name__ == "__main__":
    main()
