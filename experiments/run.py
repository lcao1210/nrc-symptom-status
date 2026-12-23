"""端到端运行实验：三种编码器的模块化pipeline、序列基线与参考基线。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from configs.datasets import add_dataset_argument, get_dataset, mappings_path
from configs.model_config import BASE_DIR, DEFAULT_SEEDS, SequenceNERHparams
from data.experiment import DEFAULT_CONTEXT_WINDOWS, context_window_radii, prepare_experiment_data
from experiments.statistics import summarize_values as _summarize_values


SEEDS = DEFAULT_SEEDS
BACKBONES = ("bert", "medbert", "ehealth")
SEQUENCE_BASELINES = ("lstm", "rcnn", "textcnn")
OFFICIAL_IMCS_SR_BASELINES = ("bert_mlc", "bert_mtl")
NER_HEAD_BASELINES = ("bert_bio", "bert_crf")
AGGREGATORS = ("max_confidence", "latest_mention", "majority_vote", "mean_probability")

# 完整实验的可编辑五卡调度。每个内层列表是对应 --gpus同位置GPU的
# FIFO队列。每个顶层任务须恰好出现一次；下方校验会拒绝遗漏、重复，
# 以及当前命令行配置已禁用的任务。
FIVE_GPU_TASK_SCHEDULE = [
    [("pipeline", "bert"), ("sequence_baseline", "lstm")],
    [("pipeline", "medbert"), ("sequence_baseline", "rcnn")],
    [("pipeline", "ehealth"), ("sequence_baseline", "textcnn")],
    [("official_imcs_sr_baseline", "bert_mlc")],
    [("official_imcs_sr_baseline", "bert_mtl"), ("ner_head_baseline", "bert_bio"), ("ner_head_baseline", "bert_crf")]
]
_TASK_LOG_CONTEXT = threading.local()


def cleanup_checkpoints_enabled():
    """判断是否删除已不再使用的实验checkpoint。"""
    return str(os.environ.get("CLEANUP_CHECKPOINTS", "0")).strip().lower() in {
        "1", "true", "yes", "on"
    }


def configured_sequence_baseline_epochs():
    """读取可选的训练轮数覆盖项，用于缩短调试模式的基线训练。"""
    value = os.environ.get("SEQUENCE_BASELINE_EPOCHS")
    if value is None:
        return None
    try:
        epochs = int(value)
    except ValueError as error:
        raise ValueError("SEQUENCE_BASELINE_EPOCHS 必须是正整数") from error
    if epochs < 1:
        raise ValueError("SEQUENCE_BASELINE_EPOCHS 必须是正整数")
    return epochs


def remove_checkpoint(checkpoint, run_dir):
    """只删除当前实验目录内的一个checkpoint，避免误删其他路径。"""
    if not cleanup_checkpoints_enabled():
        return False
    checkpoint = Path(checkpoint)
    run_dir = Path(run_dir)
    checkpoint_resolved = checkpoint.resolve()
    run_dir_resolved = run_dir.resolve()
    try:
        checkpoint_resolved.relative_to(run_dir_resolved)
    except ValueError as error:
        raise ValueError(f"拒绝删除实验目录之外的 checkpoint：{checkpoint}") from error
    if not checkpoint.exists():
        return False
    if checkpoint.is_symlink():
        checkpoint.unlink()
    elif checkpoint.is_dir():
        shutil.rmtree(checkpoint)
    else:
        checkpoint.unlink()
    task_log_print(f"已清理 checkpoint：{checkpoint}")
    return True


def remove_checkpoint_children(checkpoint_root, run_dir, keep=()):
    """删除checkpoint根目录下的子目录，keep中的路径会保留。"""
    checkpoint_root = Path(checkpoint_root)
    keep = {Path(path).resolve() for path in keep}
    removed = []
    if not cleanup_checkpoints_enabled() or not checkpoint_root.is_dir():
        return removed
    for checkpoint in checkpoint_root.iterdir():
        if checkpoint.resolve() in keep:
            continue
        if remove_checkpoint(checkpoint, run_dir):
            removed.append(str(checkpoint))
    return removed


def remove_all_checkpoints(run_dir):
    """清理当前实验目录中尚未被前序任务清理的checkpoint。"""
    run_dir = Path(run_dir)
    removed = []
    if not cleanup_checkpoints_enabled() or not run_dir.is_dir():
        return removed
    for checkpoint_root in run_dir.rglob("checkpoints"):
        removed.extend(remove_checkpoint_children(checkpoint_root, run_dir))
    for checkpoint in run_dir.rglob("checkpoint"):
        if remove_checkpoint(checkpoint, run_dir):
            removed.append(str(checkpoint))
    return removed


def collect_component_checkpoint_removals(sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results):
    """汇总各组件执行期间已删除的checkpoint，写入最终审计摘要。"""
    removed = []
    for records in sequence_results.values():
        for record in records.values():
            if record.get("checkpoint_removed"):
                removed.append(record["checkpoint"])
    for records in official_imcs_sr_results.values():
        for record in records.values():
            if record.get("checkpoint_removed"):
                removed.append(record["checkpoint"])
    for records in ner_head_results.values():
        for record in records.values():
            if record.get("checkpoint_removed"):
                removed.append(record["checkpoint"])
    for result in pipeline_results.values():
        removed.extend(result.pop("removed_checkpoints", []))
    return removed


def read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def gpu_log_path(run_dir, gpu):
    label = "cpu" if gpu is None else str(gpu)
    return Path(run_dir) / "logs" / f"gpu-{label}.log"


def task_log_print(*args, **kwargs):
    stream = getattr(_TASK_LOG_CONTEXT, "stream", None)
    if stream is not None:
        kwargs.setdefault("file", stream)
        kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def task_description(task):
    kind, name = task
    descriptions = {
        "pipeline": f"{name} pipeline",
        "sequence_baseline": f"{name} sequence baseline",
        "official_imcs_sr_baseline": f"{name} official IMCS-SR reference baseline",
        "ner_head_baseline": f"{name} NER-head baseline",
    }
    return descriptions.get(kind, f"{kind}:{name}")


@contextmanager
def gpu_task_log(log_path, gpu, queue):
    """把单个GPU worker及其全部子进程的输出重定向到专属日志。"""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous_stream = getattr(_TASK_LOG_CONTEXT, "stream", None)
    label = "cpu" if gpu is None else str(gpu)
    with open(log_path, "a", encoding="utf8", buffering=1) as stream:
        _TASK_LOG_CONTEXT.stream = stream
        task_log_print()
        task_log_print(f"===== GPU {label} worker started =====")
        task_log_print(f"queued tasks: {', '.join(f'{kind}:{name}' for kind, name in queue)}")
        try:
            yield
        except BaseException:
            task_log_print(f"===== GPU {label} worker failed =====")
            raise
        else:
            task_log_print(f"===== GPU {label} worker completed =====")
        finally:
            _TASK_LOG_CONTEXT.stream = previous_stream


@contextmanager
def gpu_task_section(gpu, task_index, task_count, task):
    """在GPU日志中为一个顶层任务划分清晰的分节。"""
    label = "cpu" if gpu is None else str(gpu)
    kind, name = task
    task_label = f"{kind}:{name}"
    separator = "-" * 72
    task_log_print()
    task_log_print(separator)
    task_log_print(f"===== GPU {label} task {task_index}/{task_count} started: {task_label} =====")
    task_log_print(f"description: {task_description(task)}")
    try:
        yield
    except BaseException:
        task_log_print(f"===== GPU {label} task {task_index}/{task_count} failed: {task_label} =====")
        task_log_print(separator)
        raise
    else:
        task_log_print(f"===== GPU {label} task {task_index}/{task_count} completed: {task_label} =====")
        task_log_print(separator)


def seed_environment(seed, backbone=None, gpu=None):
    environment = os.environ.copy()
    environment.update({
        "SEED": str(seed),
        "PYTHONHASHSEED": str(seed),
        "EVAL_LIMIT": "0",
    })
    if backbone:
        environment["MODEL_NAME"] = backbone
    if gpu is not None:
        # 每个子进程只看到一张物理GPU，避免CUDA上下文和显存相互干扰。
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return environment


def run_command(command, environment, commands):
    commands.append(" ".join(command))
    task_log_print(commands[-1])
    stream = getattr(_TASK_LOG_CONTEXT, "stream", None)
    if stream is None:
        subprocess.run(command, cwd=BASE_DIR, env=environment, check=True)
    else:
        stream.flush()
        subprocess.run(command, cwd=BASE_DIR, env=environment,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_module(module, environment, commands):
    command = [sys.executable, "-m", module]
    tracked = ("SEED", "MODEL_NAME", "RECALLER", "TRAIN_PATH", "VAL_PATH", "FINAL_EVAL_PATH", "CHECKPOINT_DIR", "METRICS_PATH", "ABLATION_MODE")
    commands.append(" ".join(f"{key}={environment[key]}" for key in tracked if key in environment) + " " + " ".join(command))
    task_log_print(commands[-1])
    stream = getattr(_TASK_LOG_CONTEXT, "stream", None)
    if stream is None:
        subprocess.run(command, cwd=BASE_DIR, env=environment, check=True)
    else:
        stream.flush()
        subprocess.run(command, cwd=BASE_DIR, env=environment,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_status_evaluation(environment, checkpoint, data_path, output_path, commands):
    run_command([sys.executable, "-m", "experiments.status_classifier_eval", "--checkpoint", str(checkpoint),
                 "--data", str(data_path), "--output", str(output_path)], environment, commands)


def run_pipeline(environment, backbone, recaller, aggregator, input_path, labels_path, local_labels_path,
                 output_dir, run_name, checkpoints, commands):
    run_command([
        sys.executable, "-m", "pipeline.inference", "--model", backbone, "--recaller", recaller,
        "--aggregator", aggregator, "--input", str(input_path), "--labels", str(labels_path),
        "--local-labels", str(local_labels_path), "--output-dir", str(output_dir), "--run-name", run_name,
        "--ner-checkpoint", str(checkpoints["ner"]), "--norm-checkpoint", str(checkpoints["norm"]),
        "--clf-checkpoint", str(checkpoints["clf"]),
    ], environment, commands)
    return Path(output_dir) / f"metrics_{run_name}_{aggregator}.json"


def dialogue_f1(prediction, labels):
    predicted = {(symptom, str(status)) for symptom, status in prediction.items()}
    gold = {(symptom, str(status)) for symptom, status in labels.items()}
    return 2 * len(predicted & gold) / (len(predicted) + len(gold)) if predicted or gold else 1.0


def paired_bootstrap(pipeline_paths, baseline_paths, labels_path, repetitions):
    import numpy as np

    labels = {key: value["implicit_info"]["Symptom"] for key, value in read_json(labels_path).items()}
    dialogue_ids = [key for key, value in labels.items() if value]
    if not dialogue_ids:
        return {
            "delta_gssi": 0.0,
            "confidence_interval_95": [0.0, 0.0],
            "two_sided_sign_probability": 1.0,
            "bootstrap_repetitions": repetitions,
            "skip_empty_gold": True,
        }
    differences = []
    for pipeline_path, baseline_path in zip(pipeline_paths, baseline_paths):
        pipeline, baseline = read_json(pipeline_path), read_json(baseline_path)
        differences.append([dialogue_f1(pipeline.get(key, {}), labels[key]) - dialogue_f1(baseline.get(key, {}), labels[key]) for key in dialogue_ids])
    differences = np.asarray(differences, dtype=float)
    generator = np.random.default_rng(42)
    samples = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        selected = generator.integers(0, len(dialogue_ids), size=len(dialogue_ids))
        samples[index] = differences[:, selected].mean()
    return {
        "delta_gssi": float(differences.mean()),
        "confidence_interval_95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
        "two_sided_sign_probability": float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))),
        "bootstrap_repetitions": repetitions,
        "skip_empty_gold": True,
    }


def summarize_values(values):
    """按配置的seed名称汇总数值，便于审计。"""
    return _summarize_values(values, seed_labels=[f"seed-{seed:04d}" for seed in SEEDS])


def select_aggregator(internal_scores):
    """用五seed的内部GSSI为每个模型系列固定一条聚合规则。"""
    return max(AGGREGATORS, key=lambda rule: summarize_values(internal_scores[rule])["mean"])


def summarize_error_records(records):
    count_keys = (
        "ner_miss",
        "standardization_error",
        "status_classification_error",
        "correct",
        "spurious_ner",
    )
    summary = {"per_seed": records}
    for key in count_keys:
        summary[key] = {"count": summarize_values([record[key] for record in records])}
        if key == "spurious_ner":
            summary[key]["predicted_proportion"] = summarize_values([
                record[key] / record["total_predicted_mentions"]
                if record["total_predicted_mentions"] else 0.0
                for record in records
            ])
        else:
            summary[key]["gold_proportion"] = summarize_values([
                record[key] / record["total_gold_mentions"]
                if record["total_gold_mentions"] else 0.0
                for record in records
            ])
    summary["denominators"] = {
        "total_gold_mentions": summarize_values([
            record["total_gold_mentions"] for record in records
        ]),
        "total_predicted_mentions": summarize_values([
            record["total_predicted_mentions"] for record in records
        ]),
    }
    return summary


def run_sequence_baselines(experiment_dir, run_dir, commands, architectures=SEQUENCE_BASELINES, gpu=None):
    results, official_labels = {}, Path(experiment_dir) / "raw" / "official_dev.json"
    epochs = configured_sequence_baseline_epochs()
    for architecture in architectures:
        results[architecture] = {}
        for seed in SEEDS:
            root = run_dir / "sequence_baselines" / architecture / f"seed-{seed:04d}"
            checkpoint = root / "checkpoint"
            internal_metrics = root / "internal_metrics.json"
            environment = seed_environment(seed, gpu=gpu)
            command = [
                sys.executable, "-m", "models.sequence_baselines", "train", "--architecture", architecture,
                "--train", str(experiment_dir / "sr" / "train.json"),
                "--validation", str(experiment_dir / "sr" / "internal_val.json"),
                "--validation-labels", str(experiment_dir / "raw" / "internal_val.json"),
                "--checkpoint", str(checkpoint), "--metrics", str(internal_metrics),
                "--context-radius", "3", "--length", "254",
            ]
            if epochs is not None:
                command.extend(["--epochs", str(epochs)])
            run_command(command, environment, commands)
            results[architecture][f"seed-{seed:04d}"] = {
                "checkpoint": str(checkpoint), "internal_metrics": str(internal_metrics),
                "internal_aggregation": {},
            }

        internal_scores = {rule: [] for rule in AGGREGATORS}
        for seed in SEEDS:
            tag, root = f"seed-{seed:04d}", run_dir / "sequence_baselines" / architecture / f"seed-{seed:04d}"
            environment = seed_environment(seed, gpu=gpu)
            for rule in AGGREGATORS:
                aggregate_root = root / "internal_aggregation" / rule
                metrics = aggregate_root / "metrics.json"
                run_command([
                    sys.executable, "-m", "models.sequence_baselines", "evaluate",
                    "--checkpoint", str(root / "checkpoint"), "--input", str(experiment_dir / "sr" / "internal_val.json"),
                    "--labels", str(experiment_dir / "raw" / "internal_val.json"),
                    "--output", str(aggregate_root / "predictions.json"),
                    "--local-output", str(aggregate_root / "local_predictions.json"),
                    "--metrics", str(metrics), "--aggregator", rule,
                ], environment, commands)
                gssi = read_json(metrics)["global"]["symptom_status"]["f1"]
                internal_scores[rule].append(gssi)
                results[architecture][tag]["internal_aggregation"][rule] = {
                    "metrics": str(metrics), "gssi": gssi,
                }

        selected_rule = select_aggregator(internal_scores)
        for seed in SEEDS:
            tag, root = f"seed-{seed:04d}", run_dir / "sequence_baselines" / architecture / f"seed-{seed:04d}"
            environment = seed_environment(seed, gpu=gpu)
            predictions, local_predictions, metrics = (
                root / "official_dev.json", root / "official_dev_local_predictions.json", root / "official_metrics.json"
            )
            run_command([
                sys.executable, "-m", "models.sequence_baselines", "evaluate", "--checkpoint", str(root / "checkpoint"),
                "--input", str(experiment_dir / "sr" / "official_dev.json"), "--labels", str(official_labels),
                "--output", str(predictions), "--local-output", str(local_predictions), "--metrics", str(metrics),
                "--aggregator", selected_rule,
            ], environment, commands)
            official_metrics = read_json(metrics)
            checkpoint_removed = remove_checkpoint(root / "checkpoint", run_dir)
            results[architecture][tag].update({
                "selected_aggregator": selected_rule,
                "official_predictions": str(predictions), "official_local_predictions": str(local_predictions),
                "official_metrics": str(metrics), "checkpoint_removed": checkpoint_removed,
                "official_lssi": official_metrics["local"]["f1"],
                "official_gssi": official_metrics["global"]["symptom_status"]["f1"],
                "official_gsi": official_metrics["global"]["symptom_only"]["f1"],
            })
    return results


def run_official_imcs_sr_baselines(experiment_dir, run_dir, commands,
                                   architectures=OFFICIAL_IMCS_SR_BASELINES, gpu=None):
    """在固定的数据划分和官方指标约定下运行BERT-MLC/MTL。

    ``models.official_imcs_sr_baselines``与模块化pipeline相互隔离：
    它只读取原始对话JSON、写出成对的轮次级与对话级预测JSON，
    不影响现有组件及其产物。
    """
    results = {}
    mappings = Path(mappings_path(get_dataset()))
    epochs_override = os.environ.get("OFFICIAL_IMCS_SR_BASELINE_EPOCHS")
    for architecture in architectures:
        results[architecture] = {}
        for seed in SEEDS:
            root = run_dir / "official_imcs_sr_baselines" / architecture / f"seed-{seed:04d}"
            checkpoint = root / "checkpoint"
            internal_metrics = root / "internal_metrics.json"
            environment = seed_environment(seed, gpu=gpu)
            command = [
                sys.executable, "-m", "models.official_imcs_sr_baselines", "train",
                "--architecture", architecture, "--model-name", "bert",
                "--train", str(experiment_dir / "raw" / "train_dedup.json"),
                "--validation", str(experiment_dir / "raw" / "internal_val.json"),
                "--mappings", str(mappings), "--checkpoint", str(checkpoint),
                "--metrics", str(internal_metrics), "--context-radius", "3", "--max-length", "256",
            ]
            if epochs_override is not None:
                command.extend(["--epochs", epochs_override])
            run_command(command, environment, commands)
            results[architecture][f"seed-{seed:04d}"] = {
                "checkpoint": str(checkpoint),
                "internal_metrics": str(internal_metrics),
                "internal_aggregation": {},
            }

        internal_scores = {rule: [] for rule in AGGREGATORS}
        for seed in SEEDS:
            tag, root = f"seed-{seed:04d}", run_dir / "official_imcs_sr_baselines" / architecture / f"seed-{seed:04d}"
            environment = seed_environment(seed, gpu=gpu)
            for rule in AGGREGATORS:
                aggregate_root = root / "internal_aggregation" / rule
                metrics = aggregate_root / "metrics.json"
                run_command([
                    sys.executable, "-m", "models.official_imcs_sr_baselines", "evaluate",
                    "--checkpoint", str(root / "checkpoint"), "--labels", str(experiment_dir / "raw" / "internal_val.json"),
                    "--mappings", str(mappings), "--output", str(aggregate_root / "predictions.json"),
                    "--local-output", str(aggregate_root / "local_predictions.json"), "--metrics", str(metrics),
                    "--aggregator", rule,
                ], environment, commands)
                gssi = read_json(metrics)["unified_metrics"]["symptom_status"]["f1"]
                internal_scores[rule].append(gssi)
                results[architecture][tag]["internal_aggregation"][rule] = {
                    "metrics": str(metrics), "gssi": gssi,
                }

        selected_rule = select_aggregator(internal_scores)
        for seed in SEEDS:
            tag, root = f"seed-{seed:04d}", run_dir / "official_imcs_sr_baselines" / architecture / f"seed-{seed:04d}"
            environment = seed_environment(seed, gpu=gpu)
            predictions, local_predictions, metrics = (
                root / "official_dev_predictions.json", root / "official_dev_local_predictions.json", root / "official_metrics.json"
            )
            run_command([
                sys.executable, "-m", "models.official_imcs_sr_baselines", "evaluate",
                "--checkpoint", str(root / "checkpoint"), "--labels", str(experiment_dir / "raw" / "official_dev.json"),
                "--mappings", str(mappings), "--output", str(predictions),
                "--local-output", str(local_predictions), "--metrics", str(metrics), "--aggregator", selected_rule,
            ], environment, commands)
            official_metrics = read_json(metrics)
            checkpoint_removed = remove_checkpoint(root / "checkpoint", run_dir)
            results[architecture][tag].update({
                "selected_aggregator": selected_rule,
                "official_predictions": str(predictions), "official_local_predictions": str(local_predictions),
                "official_metrics": str(metrics), "checkpoint_removed": checkpoint_removed,
                "official_lssi": official_metrics["unified_metrics"]["lssi"]["f1"],
                "official_gssi": official_metrics["unified_metrics"]["symptom_status"]["f1"],
                "official_gsi": official_metrics["unified_metrics"]["symptom_only"]["f1"],
            })
    return results


def run_ner_head_comparison(experiment_dir, run_dir, commands, architectures=NER_HEAD_BASELINES, gpu=None):
    """在固定BERT编码器上比较BIO、CRF和主实验的GlobalPointer head。"""
    results = {}
    for architecture in architectures:
        results[architecture] = {}
        for seed in SEEDS:
            root = run_dir / "ner_head_baselines" / architecture / f"seed-{seed:04d}"
            checkpoint = root / "checkpoint"
            metrics = root / "metrics.json"
            predictions = root / "official_predictions.json"
            environment = seed_environment(seed, "bert", gpu=gpu)
            run_command([
                sys.executable, "-m", "models.ner.sequence_baselines", "train",
                "--architecture", architecture, "--model-name", "bert",
                "--train", str(experiment_dir / "sr" / "train.json"),
                "--validation", str(experiment_dir / "sr" / "internal_val.json"),
                "--official", str(experiment_dir / "sr" / "official_dev.json"),
                "--epochs", str(SequenceNERHparams.epochs),
                "--batch-size", str(SequenceNERHparams.batch_size),
                "--max-length", str(SequenceNERHparams.max_length),
                "--learning-rate", str(SequenceNERHparams.lr),
                "--checkpoint", str(checkpoint), "--metrics", str(metrics),
                "--official-predictions", str(predictions),
            ], environment, commands)
            metric_data = read_json(metrics)
            checkpoint_removed = remove_checkpoint(checkpoint, run_dir)
            results[architecture][f"seed-{seed:04d}"] = {
                "checkpoint": str(checkpoint),
                "checkpoint_removed": checkpoint_removed,
                "metrics": str(metrics),
                "official_predictions": str(predictions),
                "official": metric_data["official_development"],
            }
    return results


def run_backbone(experiment_dir, run_dir, backbone, recallers, run_ablations, commands, gpu=None):
    internal_labels = experiment_dir / "raw" / "internal_val.json"
    official_labels = experiment_dir / "raw" / "official_dev.json"
    manifest = read_json(experiment_dir / "manifest.json") if (experiment_dir / "manifest.json").is_file() else {}
    windows = context_window_radii(manifest.get("context_windows") or DEFAULT_CONTEXT_WINDOWS)
    window_scores = {window: [] for window in windows}
    seed_records = {}
    removed_checkpoints = []
    for seed in SEEDS:
        tag, root = f"seed-{seed:04d}", run_dir / "pipelines" / backbone / f"seed-{seed:04d}"
        environment = seed_environment(seed, backbone, gpu=gpu)
        ner_checkpoint, ner_metrics = root / "checkpoints" / "ner", root / "results" / "ner.json"
        run_module("models.ner.globalpointer.train", {**environment,
                   "TRAIN_PATH": str(experiment_dir / "sr" / "train.json"),
                   "VAL_PATH": str(experiment_dir / "sr" / "internal_val.json"),
                   "FINAL_EVAL_PATH": str(experiment_dir / "sr" / "official_dev.json"),
                   "CHECKPOINT_DIR": str(ner_checkpoint), "METRICS_PATH": str(ner_metrics)}, commands)
        classifiers = {}
        for window in windows:
            checkpoint = root / "checkpoints" / f"status-cwl-{window}"
            metrics = root / "results" / "context_windows" / f"cwl-{window}.json"
            run_module("models.classification.train", {**environment,
                       "TRAIN_PATH": str(experiment_dir / "classification" / f"cwl-{window}" / "train.json"),
                       "VAL_PATH": str(experiment_dir / "classification" / f"cwl-{window}" / "internal_val.json"),
                       "CHECKPOINT_DIR": str(checkpoint)}, commands)
            run_status_evaluation(environment, checkpoint,
                                  experiment_dir / "classification" / f"cwl-{window}" / "internal_val.json",
                                  metrics, commands)
            score = read_json(metrics)["macro_f1"]
            window_scores[window].append(score)
            classifiers[window] = {
                "checkpoint": str(checkpoint),
                "metrics": str(metrics),
                "macro_f1": score,
            }
        normalizers = {}
        normalizer_metrics = {}
        for recaller in recallers:
            checkpoint = root / "checkpoints" / f"normalizer-{recaller}"
            run_module("models.norm.retrieval.train", {**environment, "RECALLER": recaller,
                       "TRAIN_PATH": str(experiment_dir / "norm" / f"train.{recaller}.json"),
                       "VAL_PATH": str(experiment_dir / "norm" / f"internal_val.{recaller}.json"),
                       "CHECKPOINT_DIR": str(checkpoint)}, commands)
            official_metrics = root / "results" / "normalization" / f"{recaller}_official.json"
            run_command([
                sys.executable, "-m", "models.norm.retrieval.evaluate",
                "--checkpoint", str(checkpoint),
                "--data", str(experiment_dir / "norm" / f"official_dev.{recaller}.json"),
                "--output", str(official_metrics),
            ], environment, commands)
            normalizers[recaller] = str(checkpoint)
            normalizer_metrics[recaller] = str(official_metrics)
        seed_records[tag] = {"ner": {"checkpoint": str(ner_checkpoint), "metrics": str(ner_metrics)},
                             "classifiers": classifiers, "normalizers": normalizers,
                             "normalizer_metrics": normalizer_metrics}

    selected_window = max(windows, key=lambda window: summarize_values(window_scores[window])["mean"])
    for seed in SEEDS:
        tag, root = f"seed-{seed:04d}", run_dir / "pipelines" / backbone / f"seed-{seed:04d}"
        environment = seed_environment(seed, backbone, gpu=gpu)
        classifier = seed_records[tag]["classifiers"][selected_window]
        official_metrics = root / "results" / "context_windows" / f"cwl-{selected_window}_official.json"
        run_status_evaluation(
            environment,
            Path(classifier["checkpoint"]),
            experiment_dir / "classification" / f"cwl-{selected_window}" / "official_dev.json",
            official_metrics,
            commands,
        )
        classifier["official_metrics"] = str(official_metrics)
        classifier["official_macro_f1"] = read_json(official_metrics)["macro_f1"]
    aggregation_scores = {recaller: {rule: [] for rule in AGGREGATORS} for recaller in recallers}
    for seed in SEEDS:
        tag, root = f"seed-{seed:04d}", run_dir / "pipelines" / backbone / f"seed-{seed:04d}"
        environment = seed_environment(seed, backbone, gpu=gpu)
        selected_classifier = Path(seed_records[tag]["classifiers"][selected_window]["checkpoint"])
        if run_ablations:
            ablations = {}
            for variant in ("context_norm", "context_nonorm", "nocontext_norm", "nocontext_nonorm"):
                checkpoint, metrics = root / "checkpoints" / f"ablation-{variant}", root / "results" / "ablations" / f"{variant}.json"
                run_module("models.ablation.train", {**environment, "ABLATION_MODE": f"ablation_{variant}",
                           "TRAIN_PATH": str(experiment_dir / "ablation" / f"cwl-{selected_window}" / variant / "train.json"),
                           "VAL_PATH": str(experiment_dir / "ablation" / f"cwl-{selected_window}" / variant / "internal_val.json"),
                           "CHECKPOINT_DIR": str(checkpoint)}, commands)
                run_status_evaluation(environment, checkpoint,
                                      experiment_dir / "ablation" / f"cwl-{selected_window}" / variant / "internal_val.json",
                                      metrics, commands)
                official_metrics = root / "results" / "ablations" / f"{variant}_official.json"
                run_status_evaluation(environment, checkpoint,
                                      experiment_dir / "ablation" / f"cwl-{selected_window}" / variant / "official_dev.json",
                                      official_metrics, commands)
                ablations[variant] = {"internal": str(metrics), "official": str(official_metrics)}
                if remove_checkpoint(checkpoint, run_dir):
                    removed_checkpoints.append(str(checkpoint))
            seed_records[tag]["ablations"] = ablations
        for recaller in recallers:
            checkpoints = {"ner": Path(seed_records[tag]["ner"]["checkpoint"]), "norm": Path(seed_records[tag]["normalizers"][recaller]), "clf": selected_classifier}
            for rule in AGGREGATORS:
                name = f"{tag}-internal-{recaller}"
                metrics = run_pipeline(environment, backbone, recaller, rule,
                                       experiment_dir / "pipeline" / f"cwl-{selected_window}" / "internal_val.json", internal_labels,
                                       experiment_dir / "sr" / "internal_val.json", root / "results" / "pipeline" / "internal" / recaller,
                                       name, checkpoints, commands)
                aggregation_scores[recaller][rule].append(read_json(metrics)["global"]["symptom_status"]["f1"])

    selected_aggregators = {recaller: max(AGGREGATORS, key=lambda rule: summarize_values(aggregation_scores[recaller][rule])["mean"])
                            for recaller in recallers}
    for seed in SEEDS:
        tag, root = f"seed-{seed:04d}", run_dir / "pipelines" / backbone / f"seed-{seed:04d}"
        environment = seed_environment(seed, backbone, gpu=gpu)
        seed_records[tag]["official"] = {}
        seed_records[tag]["official_aggregation"] = {}
        for recaller, selected_rule in selected_aggregators.items():
            checkpoints = {"ner": Path(seed_records[tag]["ner"]["checkpoint"]), "norm": Path(seed_records[tag]["normalizers"][recaller]),
                           "clf": Path(seed_records[tag]["classifiers"][selected_window]["checkpoint"])}
            seed_records[tag]["official_aggregation"][recaller] = {}
            name = f"{tag}-official-{recaller}-{selected_rule}"
            metrics = run_pipeline(environment, backbone, recaller, selected_rule,
                                   experiment_dir / "pipeline" / f"cwl-{selected_window}" / "official_dev.json", official_labels,
                                   experiment_dir / "sr" / "official_dev.json", root / "results" / "pipeline" / "official_dev" / recaller,
                                   name, checkpoints, commands)
            metric_data = read_json(metrics)
            record = {
                "metrics": str(metrics),
                "predictions": str(metrics.parent / f"global_{name}_{selected_rule}.json"),
                "gssi": metric_data["global"]["symptom_status"]["f1"],
                "lssi": metric_data["local"]["f1"],
                "gsi": metric_data["global"]["symptom_only"]["f1"],
            }
            seed_records[tag]["official_aggregation"][recaller][selected_rule] = record
            error_path = root / "results" / "pipeline" / "official_dev" / recaller / f"error_{name}.json"
            run_command([
                sys.executable, "-m", "experiments.error_analysis",
                "--predictions", str(metrics.parent / f"local_{name}.json"),
                "--labels", str(official_labels),
                "--output", str(error_path),
            ], environment, commands)
            record["error_analysis"] = str(error_path)
            seed_records[tag]["official"][recaller] = record

    # 主pipeline的全部评估完成后，NER、标准化和未选中的分类器不再被使用。
    # 若后续还要画注意力图，只保留每个seed的最终分类器到可视化结束。
    if cleanup_checkpoints_enabled():
        keep_checkpoints = []
        if os.environ.get("SKIP_VISUALIZATION", "false").lower() != "true":
            keep_checkpoints = [
                run_dir / "pipelines" / backbone / f"seed-{seed:04d}" / "checkpoints" / f"status-cwl-{selected_window}"
                for seed in SEEDS
            ]
        for seed in SEEDS:
            checkpoint_root = run_dir / "pipelines" / backbone / f"seed-{seed:04d}" / "checkpoints"
            removed_checkpoints.extend(remove_checkpoint_children(checkpoint_root, run_dir, keep=keep_checkpoints))

    return {"context_window_scores": window_scores, "selected_context_window": selected_window,
            "aggregation_scores": aggregation_scores, "selected_aggregators": selected_aggregators,
            "seed_runs": seed_records, "removed_checkpoints": removed_checkpoints}


def build_aggregate_summary(sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results):
    aggregate = {
        "sequence_baselines": {}, "official_imcs_sr_baselines": {},
        "ner_head_baselines": {}, "pipelines": {},
    }
    for architecture, records in sequence_results.items():
        first_record = next(iter(records.values()))
        aggregate["sequence_baselines"][architecture] = {
            "lssi": summarize_values([record["official_lssi"] for record in records.values()]),
            "gssi": summarize_values([record["official_gssi"] for record in records.values()]),
            "gsi": summarize_values([record["official_gsi"] for record in records.values()]),
            "selected_aggregator": first_record["selected_aggregator"],
            "aggregation_internal": {
                rule: summarize_values([
                    record["internal_aggregation"][rule]["gssi"] for record in records.values()
                ]) for rule in AGGREGATORS
            },
            "metric_contract": {
                "lssi": "mean utterance-level symptom-status set F1; empty-gold utterances excluded",
                "gssi": "mean dialogue-level symptom-status F1; empty-gold dialogues excluded",
                "gsi": "mean dialogue-level symptom-only F1; empty-gold dialogues excluded",
            },
        }

    for architecture, records in official_imcs_sr_results.items():
        first_record = next(iter(records.values()))
        aggregate["official_imcs_sr_baselines"][architecture] = {
            "lssi": summarize_values([record["official_lssi"] for record in records.values()]),
            "gssi": summarize_values([record["official_gssi"] for record in records.values()]),
            "gsi": summarize_values([record["official_gsi"] for record in records.values()]),
            "selected_aggregator": first_record["selected_aggregator"],
            "aggregation_internal": {
                rule: summarize_values([
                    record["internal_aggregation"][rule]["gssi"] for record in records.values()
                ]) for rule in AGGREGATORS
            },
            "metric_contract": {
                "lssi": "mean utterance-level symptom-status set F1; empty-gold utterances excluded",
                "gssi": "mean dialogue-level symptom-status F1; empty-gold dialogues excluded",
                "gsi": "mean dialogue-level symptom-only F1; empty-gold dialogues excluded",
            },
        }

    for architecture, records in ner_head_results.items():
        official_values = [record["official"] for record in records.values()]
        aggregate["ner_head_baselines"][architecture] = {
            "precision": summarize_values([value["precision"] for value in official_values]),
            "recall": summarize_values([value["recall"] for value in official_values]),
            "f1": summarize_values([value["f1"] for value in official_values]),
            "gold_spans": summarize_values([value["gold_spans"] for value in official_values]),
            "tokenizable_gold_spans": summarize_values([
                value["tokenizable_gold_spans"] for value in official_values
            ]),
            "dropped_gold_spans": summarize_values([
                value["dropped_gold_spans"] for value in official_values
            ]),
        }

    for backbone, result in pipeline_results.items():
        backbone_summary = {
            "selected_context_window": result["selected_context_window"],
            "selected_aggregators": result["selected_aggregators"],
            "ner_official": {},
            "context_windows_internal": {},
            "selected_context_window_official": {},
            "status_classification_official": {},
            "normalization_official": {},
            "aggregation_internal": {},
            "aggregation_official": {},
            "ablation_official": {},
            "end_to_end": {},
            "error_analysis_official": {},
        }
        ner_values = [
            read_json(seed_record["ner"]["metrics"])["official_development"]
            for seed_record in result["seed_runs"].values()
        ]
        backbone_summary["ner_official"] = {
            "precision": summarize_values([value["precision"] for value in ner_values]),
            "recall": summarize_values([value["recall"] for value in ner_values]),
            "f1": summarize_values([value["f1"] for value in ner_values]),
            "bio_precision": summarize_values([value["bio_precision"] for value in ner_values]),
            "bio_recall": summarize_values([value["bio_recall"] for value in ner_values]),
            "bio_f1": summarize_values([value["bio_f1"] for value in ner_values]),
            "gold_spans": summarize_values([value["gold_spans"] for value in ner_values]),
            "tokenizable_gold_spans": summarize_values([value["tokenizable_gold_spans"] for value in ner_values]),
            "dropped_gold_spans": summarize_values([value["dropped_gold_spans"] for value in ner_values]),
        }
        if any("ablations" in seed_record for seed_record in result["seed_runs"].values()):
            for variant in ("context_norm", "context_nonorm", "nocontext_norm", "nocontext_nonorm"):
                values = [
                    read_json(seed_record["ablations"][variant]["official"])["macro_f1"]
                    for seed_record in result["seed_runs"].values()
                ]
                backbone_summary["ablation_official"][variant] = summarize_values(values)
        for window, values in result["context_window_scores"].items():
            backbone_summary["context_windows_internal"][str(window)] = summarize_values(values)
        selected_window = result["selected_context_window"]
        selected_official_values = [
            read_json(seed_record["classifiers"][selected_window]["official_metrics"])["macro_f1"]
            for seed_record in result["seed_runs"].values()
        ]
        backbone_summary["selected_context_window_official"] = summarize_values(selected_official_values)
        classifier_metrics = [
            read_json(seed_record["classifiers"][selected_window]["official_metrics"])
            for seed_record in result["seed_runs"].values()
        ]
        backbone_summary["status_classification_official"] = {
            "macro_f1": summarize_values([value["macro_f1"] for value in classifier_metrics]),
            "negative_f1": summarize_values([
                value["per_class"]["0"]["f1-score"] for value in classifier_metrics
            ]),
            "positive_f1": summarize_values([
                value["per_class"]["1"]["f1-score"] for value in classifier_metrics
            ]),
            "unknown_f1": summarize_values([
                value["per_class"]["2"]["f1-score"] for value in classifier_metrics
            ]),
        }

        for recaller in result["selected_aggregators"]:
            normalizer_values = [
                read_json(seed_record["normalizer_metrics"][recaller])["metrics"]
                for seed_record in result["seed_runs"].values()
            ]
            backbone_summary["normalization_official"][recaller] = {
                "recall_at_20": summarize_values([value["recall_at_20"] for value in normalizer_values]),
                "mrr_at_20": summarize_values([value["mrr_at_20"] for value in normalizer_values]),
            }

            backbone_summary["aggregation_internal"][recaller] = {
                rule: summarize_values(values)
                for rule, values in result["aggregation_scores"][recaller].items()
            }

            selected_rule = result["selected_aggregators"][recaller]
            records = [
                seed_record["official_aggregation"][recaller][selected_rule]
                for seed_record in result["seed_runs"].values()
            ]
            backbone_summary["aggregation_official"][recaller] = {
                selected_rule: summarize_values([record["gssi"] for record in records])
            }
            backbone_summary["end_to_end"][recaller] = {
                "lssi": summarize_values([record["lssi"] for record in records]),
                "gssi": summarize_values([record["gssi"] for record in records]),
                "gsi": summarize_values([record["gsi"] for record in records]),
            }
            error_records = []
            for seed in SEEDS:
                record = read_json(
                    result["seed_runs"][f"seed-{seed:04d}"]["official"][recaller]["error_analysis"]
                )
                record["seed"] = seed
                error_records.append(record)
            backbone_summary["error_analysis_official"][recaller] = summarize_error_records(error_records)
        aggregate["pipelines"][backbone] = backbone_summary
    return aggregate


def parse_gpu_ids(value=None):
    value = value if value is not None else os.environ.get("GPUS", "0")
    if isinstance(value, (tuple, list)):
        values = [str(item).strip() for item in value]
    else:
        values = [item.strip() for item in str(value).split(",")]
    values = [item for item in values if item]
    return tuple(None if item.lower() in {"cpu", "none"} else item for item in values) or (None,)


def scheduled_task_queues(tasks, active_gpus):
    """优先使用可编辑的五卡完整调度，否则轮询分配。"""
    if len(active_gpus) != len(FIVE_GPU_TASK_SCHEDULE):
        return None
    queues = [list(queue) for queue in FIVE_GPU_TASK_SCHEDULE]
    scheduled_tasks = [task for queue in queues for task in queue]
    expected_tasks = set(tasks)
    scheduled_set = set(scheduled_tasks)
    if len(scheduled_tasks) != len(scheduled_set):
        raise ValueError("FIVE_GPU_TASK_SCHEDULE contains duplicate tasks")
    if scheduled_set != expected_tasks:
        missing = sorted(expected_tasks - scheduled_set)
        unexpected = sorted(scheduled_set - expected_tasks)
        raise ValueError(
            "FIVE_GPU_TASK_SCHEDULE does not match the active task set; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return queues


def run_component_task(task, experiment_dir, run_dir, recallers, run_ablations, gpu):
    kind, name = task
    commands = []
    if kind == "pipeline":
        result = run_backbone(experiment_dir, run_dir, name, recallers, run_ablations, commands, gpu=gpu)
    elif kind == "sequence_baseline":
        result = run_sequence_baselines(experiment_dir, run_dir, commands, (name,), gpu=gpu)
    elif kind == "official_imcs_sr_baseline":
        result = run_official_imcs_sr_baselines(experiment_dir, run_dir, commands, (name,), gpu=gpu)
    elif kind == "ner_head_baseline":
        result = run_ner_head_comparison(experiment_dir, run_dir, commands, (name,), gpu=gpu)
    else:
        raise ValueError(f"未知的实验任务：{kind}")
    return kind, name, result, commands


def run_components_parallel(experiment_dir, run_dir, backbones, recallers, run_ablations,
                            run_ner_head_baselines, run_official_imcs_sr_baselines, gpus, max_workers):
    """并行运行相互独立的顶层实验，每个任务绑定一张GPU。"""
    tasks = [("pipeline", backbone) for backbone in backbones]
    tasks.extend(("sequence_baseline", architecture) for architecture in SEQUENCE_BASELINES)
    if run_official_imcs_sr_baselines:
        tasks.extend(("official_imcs_sr_baseline", architecture) for architecture in OFFICIAL_IMCS_SR_BASELINES)
    if run_ner_head_baselines:
        tasks.extend(("ner_head_baseline", architecture) for architecture in NER_HEAD_BASELINES)

    gpu_ids = parse_gpu_ids(gpus)
    requested_workers = max_workers if max_workers and max_workers > 0 else len(gpu_ids)
    worker_count = min(requested_workers, len(gpu_ids), len(tasks))
    if worker_count < 1:
        raise ValueError("并行执行至少需要一张工作 GPU")

    sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results = {}, {}, {}, {}
    commands = []
    active_gpus = gpu_ids[:worker_count]
    task_queues = scheduled_task_queues(tasks, active_gpus)
    if task_queues is None:
        task_queues = [[] for _ in active_gpus]
        for index, task in enumerate(tasks):
            task_queues[index % len(active_gpus)].append(task)
        task_log_print("parallel task scheduling: automatic round-robin")
    else:
        task_log_print("parallel task scheduling: editable FIVE_GPU_TASK_SCHEDULE")

    task_log_print("parallel worker logs:")
    for gpu, queue in zip(active_gpus, task_queues):
        if queue:
            task_log_print(f"  GPU {gpu}: {gpu_log_path(run_dir, gpu)}")

    def run_gpu_queue(gpu, queue):
        with gpu_task_log(gpu_log_path(run_dir, gpu), gpu, queue):
            results = []
            for task_index, task in enumerate(queue, start=1):
                with gpu_task_section(gpu, task_index, len(queue), task):
                    results.append(
                        run_component_task(task, experiment_dir, run_dir, recallers, run_ablations, gpu)
                    )
            return results

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(run_gpu_queue, gpu, queue)
            for gpu, queue in zip(active_gpus, task_queues)
            if queue
        ]
        for future in as_completed(futures):
            for kind, name, result, task_commands in future.result():
                commands.extend(task_commands)
                if kind == "pipeline":
                    pipeline_results[name] = result
                elif kind == "sequence_baseline":
                    sequence_results.update(result)
                elif kind == "official_imcs_sr_baseline":
                    official_imcs_sr_results.update(result)
                else:
                    ner_head_results.update(result)
    return sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results, commands


def run_experiment(experiment_dir, run_dir, backbones, recallers, run_ablations,
                   bootstrap_repetitions, run_ner_head_baselines=True, run_official_imcs_sr_baselines=True,
                   parallel=False, gpus=None, max_workers=0):
    experiment_dir, run_dir = Path(experiment_dir), Path(run_dir)
    manifest = read_json(experiment_dir / "manifest.json")
    if manifest["official_development_role"] not in {"final evaluation only", "debug subset only"}:
        raise ValueError("官方开发集用途标记不合法")
    run_dir.mkdir(parents=True, exist_ok=False)
    if parallel:
        sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results, commands = run_components_parallel(
            experiment_dir,
            run_dir,
            backbones,
            recallers,
            run_ablations,
            run_ner_head_baselines,
            run_official_imcs_sr_baselines,
            gpus,
            max_workers,
        )
    else:
        commands = []
        sequence_results = run_sequence_baselines(experiment_dir, run_dir, commands)
        official_imcs_sr_results = (
            run_official_imcs_sr_baselines(experiment_dir, run_dir, commands)
            if run_official_imcs_sr_baselines else {}
        )
        ner_head_results = (
            run_ner_head_comparison(experiment_dir, run_dir, commands)
            if run_ner_head_baselines else {}
        )
        pipeline_results = {backbone: run_backbone(experiment_dir, run_dir, backbone, recallers, run_ablations, commands)
                            for backbone in backbones}
    comparisons = {}
    official_labels = experiment_dir / "raw" / "official_dev.json"
    for backbone, result in pipeline_results.items():
        for recaller in recallers:
            pipeline_paths = [result["seed_runs"][f"seed-{seed:04d}"]["official"][recaller]["predictions"] for seed in SEEDS]
            for baseline, records in sequence_results.items():
                baseline_paths = [records[f"seed-{seed:04d}"]["official_predictions"] for seed in SEEDS]
                comparisons[f"{backbone}:{recaller}_vs_{baseline}"] = paired_bootstrap(pipeline_paths, baseline_paths, official_labels, bootstrap_repetitions)
            for baseline, records in official_imcs_sr_results.items():
                baseline_paths = [records[f"seed-{seed:04d}"]["official_predictions"] for seed in SEEDS]
                comparisons[f"{backbone}:{recaller}_vs_{baseline}"] = paired_bootstrap(
                    pipeline_paths, baseline_paths, official_labels, bootstrap_repetitions
                )
    component_removed_checkpoints = collect_component_checkpoint_removals(
        sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results
    )
    summary = {
        "experiment_manifest": str(experiment_dir / "manifest.json"), "backbones": list(backbones), "seeds": list(SEEDS),
        "sequence_baselines": sequence_results, "official_imcs_sr_baselines": official_imcs_sr_results,
        "ner_head_baselines": ner_head_results,
        "pipelines": pipeline_results,
        "paired_bootstrap": comparisons, "commands": commands,
        "aggregate": build_aggregate_summary(
            sequence_results, official_imcs_sr_results, ner_head_results, pipeline_results
        ),
    }
    write_json(run_dir / "summary.json", summary)

    visualization_requested = os.environ.get("SKIP_VISUALIZATION") != "true"
    if not visualization_requested:
        removed_checkpoints = component_removed_checkpoints + remove_all_checkpoints(run_dir)
        summary["checkpoint_cleanup"] = {
            "enabled": cleanup_checkpoints_enabled(),
            "removed": removed_checkpoints,
            "visualization": "skipped",
        }
        write_json(run_dir / "summary.json", summary)
        return

    # 所有官方指标写入完成后才生成图表；可视化命令只读取已有产物，
    # 不会重新训练或重新评估模型。
    primary_backbone = "bert" if "bert" in backbones else backbones[0]
    primary_recaller = "bge" if "bge" in recallers else recallers[0]
    visualization_command = [
        sys.executable,
        "-m",
        "visualization.generate",
        "--run-dir",
        str(run_dir),
        "--primary-backbone",
        primary_backbone,
        "--primary-recaller",
        primary_recaller,
    ]
    visualization_succeeded = False
    try:
        run_command(visualization_command, seed_environment(SEEDS[0]), commands)
        visualization_manifest = run_dir / "visualization" / "visualization_manifest.json"
        if visualization_manifest.exists():
            summary["visualization_manifest"] = str(visualization_manifest)
            visualization_succeeded = True
        else:
            summary["visualization_error"] = "visualization command completed without a manifest"
    except subprocess.CalledProcessError as error:
        summary["visualization_error"] = f"visualization failed with exit code {error.returncode}"
    removed_checkpoints = list(component_removed_checkpoints)
    if visualization_succeeded:
        removed_checkpoints.extend(remove_all_checkpoints(run_dir))
    summary["checkpoint_cleanup"] = {
        "enabled": cleanup_checkpoints_enabled(),
        "removed": removed_checkpoints,
        "visualization": "completed" if visualization_succeeded else "failed; selected classifier checkpoints retained",
    }
    write_json(run_dir / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行主实验：BERT、MedBERT、EHealth 与三种序列基线。")
    add_dataset_argument(parser)
    parser.add_argument("--experiment-dir", default=None,
                        help="缺省时按数据集取注册表里的实验目录")
    parser.add_argument("--run-dir", default=None,
                        help="缺省时按数据集取注册表里的结果目录")
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--recallers", default="bge")
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--skip-ner-head-baselines", action="store_true",
                        help="跳过 BERT-BIO 和 BERT-CRF 的 NER 组件对比。")
    parser.add_argument("--skip-official-imcs-sr-baselines", action="store_true",
                        help="跳过官方 IMCS-SR BERT-MLC/BERT-MTL 端到端参考基线")
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--parallel", action="store_true",
                        help="并行运行相互独立的顶层任务，每个任务占用一张 GPU")
    parser.add_argument("--gpus", default=None,
                        help="并行任务使用的 GPU 编号，多个用逗号分隔，例如 0,1,2,3")
    parser.add_argument("--max-workers", type=int, default=0,
                        help="最大并发任务数；0 表示使用全部指定 GPU")
    parser.add_argument("--prepare-data", action="store_true")
    args = parser.parse_args()
    spec = get_dataset(args.dataset)
    # 子进程通过seed_environment复制当前环境，因此这里设置一次即可让所有模块落到同一数据集。
    os.environ["DATASET"] = spec.dataset_id
    experiment_dir = args.experiment_dir or spec.experiment_dir
    run_dir = args.run_dir or spec.run_dir
    if args.prepare_data:
        prepare_experiment_data(experiment_dir, dataset=spec.dataset_id)
    if not (Path(experiment_dir) / "manifest.json").exists():
        raise FileNotFoundError("请先运行 python -m data.experiment 生成实验数据")
    manifest = read_json(Path(experiment_dir) / "manifest.json")
    if manifest.get("dataset") not in (None, spec.dataset_id):
        raise ValueError(
            f"{experiment_dir} 是按 {manifest['dataset']} 生成的，与 --dataset {spec.dataset_id} 不符"
        )
    selected_backbones = tuple(value.strip() for value in args.backbones.split(",") if value.strip())
    if set(selected_backbones) - set(BACKBONES):
        raise ValueError(f"仅支持：{', '.join(BACKBONES)}")
    selected_recallers = tuple(value.strip() for value in args.recallers.split(",") if value.strip())
    if set(selected_recallers) - {"bge", "bm25"}:
        raise ValueError("recallers 仅支持：bge、bm25")
    run_experiment(experiment_dir, run_dir, selected_backbones,
                   selected_recallers,
                   args.run_ablations, args.bootstrap_repetitions,
                   run_ner_head_baselines=not args.skip_ner_head_baselines,
                   run_official_imcs_sr_baselines=not args.skip_official_imcs_sr_baselines,
                   parallel=args.parallel,
                   gpus=args.gpus,
                   max_workers=args.max_workers)
