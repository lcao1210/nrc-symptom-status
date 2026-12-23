"""根据保存的实验JSON生成可复现的错误分析图表。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualization.attention_analysis import generate_attention_artifact
from configs.model_config import DEFAULT_SEEDS


matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})


STATUS_NAMES = ("Absent (0)", "Present (1)", "Uncertain (2)")
BACKBONE_NAMES = {"bert": "BERT", "medbert": "MedBERT", "ehealth": "ehealth"}


def _read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def _summary_seeds(summary):
    """优先使用实验汇总中的seed，兼容自定义和debug实验。"""
    values = summary.get("seeds", DEFAULT_SEEDS)
    seeds = tuple(int(value) for value in values)
    if not seeds:
        raise ValueError("summary.json 中没有可用的随机种子")
    return seeds


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _metric_confusion(metric_path):
    metric = _read_json(metric_path)
    matrix = None
    for container_name in ("global", "unified_metrics", None):
        container = metric if container_name is None else metric.get(container_name, {})
        if isinstance(container, dict):
            matrix = container.get("confusion_matrix")
        if matrix is not None:
            break
    if matrix is None:
        raise KeyError(f"指标文件缺少 confusion_matrix：{metric_path}")
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"confusion_matrix 必须为 3x3，实际为 {matrix.shape}：{metric_path}")
    return matrix


def _aggregate_matrices(metric_paths):
    matrices = [_metric_confusion(path) for path in metric_paths]
    counts = np.sum(np.stack(matrices, axis=0), axis=0)
    row_totals = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_totals, out=np.zeros_like(counts), where=row_totals != 0)
    return {
        "metric_paths": [str(path) for path in metric_paths],
        "per_seed_counts": [matrix.tolist() for matrix in matrices],
        "counts_sum": counts.tolist(),
        "row_normalized": normalized.tolist(),
        "normalization": "row-wise by gold status after summing all available official-development seed matrices",
    }


def _plot_confusion_matrices(entries, output_path, title):
    if len(entries) == 8:
        ncols = 4
    else:
        ncols = 4 if len(entries) >= 5 else 2 if len(entries) == 4 else len(entries)
    nrows = int(np.ceil(len(entries) / ncols))
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.2, 3.9) if len(entries) == 8 else (3.15 * ncols, 3.15 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes.ravel()
    image = None
    for index, (axis, entry) in enumerate(zip(axes, entries)):
        matrix = np.asarray(entry["row_normalized"], dtype=float) * 100.0
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for row in range(3):
            for column in range(3):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    color="white" if value >= 55 else "black",
                    fontsize=6.5,
                )
        axis.set_xticks(range(3), STATUS_NAMES, rotation=35, ha="right", fontsize=6)
        axis.set_yticks(range(3), STATUS_NAMES, fontsize=6)
        axis.tick_params(length=2, pad=1)
        if index // ncols == nrows - 1:
            axis.set_xlabel("Predicted status", fontsize=7, labelpad=2)
        else:
            axis.set_xlabel("")
            axis.set_xticklabels([])
        if index % ncols == 0:
            axis.set_ylabel("Gold status", fontsize=7, labelpad=2)
        else:
            axis.set_ylabel("")
            axis.set_yticklabels([])
        axis.set_title(entry["name"], fontsize=8, pad=3)
    for axis in axes[len(entries):]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=10)
    if image is not None:
        colorbar = figure.colorbar(
            image,
            ax=axes[:len(entries)].tolist(),
            orientation="horizontal",
            fraction=0.035,
            shrink=0.58,
            pad=0.10,
            aspect=45,
        )
        colorbar.ax.tick_params(labelsize=6, length=2)
        colorbar.set_label("Row percentage", fontsize=7, labelpad=3)
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def _pipeline_metric_paths(summary, backbone, recaller):
    paths = []
    pipeline = summary["pipelines"][backbone]
    for seed in _summary_seeds(summary):
        seed_record = pipeline["seed_runs"][f"seed-{seed:04d}"]
        paths.append(Path(seed_record["official"][recaller]["metrics"]))
    return paths


def _sequence_metric_paths(summary, architecture):
    return [
        Path(summary["sequence_baselines"][architecture][f"seed-{seed:04d}"]["official_metrics"])
        for seed in _summary_seeds(summary)
    ]


def _official_metric_paths(summary, architecture):
    records = summary.get("official_imcs_sr_baselines", {}).get(architecture)
    if not records:
        raise KeyError(
            f"summary.json 缺少 official_imcs_sr_baselines.{architecture}；"
            "请先完成 BERT-MLC/BERT-MTL 正式实验"
        )
    paths = []
    for seed in _summary_seeds(summary):
        record = records.get(f"seed-{seed:04d}")
        if not record or not record.get("official_metrics"):
            raise KeyError(
                f"官方基线 {architecture} 缺少 seed-{seed:04d} 的 official_metrics"
            )
        paths.append(Path(record["official_metrics"]))
    return paths


def _build_confusion_artifacts(summary, output_dir, primary_backbone, primary_recaller):
    output_dir = Path(output_dir)
    figures = []
    matrices = {}

    all_entries = []
    for architecture, name in (
        ("textcnn", "TextCNN"),
        ("rcnn", "RCNN"),
        ("lstm", "LSTM"),
    ):
        key = f"sequence.{architecture}"
        aggregate = _aggregate_matrices(_sequence_metric_paths(summary, architecture))
        aggregate["name"] = name
        matrices[key] = aggregate
        all_entries.append(aggregate)

    for architecture, name in (
        ("bert_mlc", "BERT-MLC"),
        ("bert_mtl", "BERT-MTL"),
    ):
        key = f"official_imcs_sr.{architecture}"
        aggregate = _aggregate_matrices(_official_metric_paths(summary, architecture))
        aggregate["name"] = name
        matrices[key] = aggregate
        all_entries.append(aggregate)

    for backbone in ("bert", "medbert", "ehealth"):
        key = f"pipeline.{backbone}.{primary_recaller}"
        aggregate = _aggregate_matrices(_pipeline_metric_paths(summary, backbone, primary_recaller))
        aggregate["name"] = f"{BACKBONE_NAMES[backbone]}+{primary_recaller.upper()}"
        matrices[key] = aggregate
        all_entries.append(aggregate)

    combined_figure = output_dir / "confusion_matrix_all_models_rcnn.png"
    _plot_confusion_matrices(
        all_entries,
        combined_figure,
        "Status confusion matrices on the official development split",
    )
    figures.append({
        "type": "confusion_matrix",
        "scope": "all_model_conditions",
        "figure": str(combined_figure),
        "conditions": [entry["name"] for entry in all_entries],
    })
    return figures, matrices


def generate_visualizations(
    run_dir,
    primary_backbone="bert",
    primary_recaller="bge",
    skip_attention=False,
    attention_seed=42,
    attention_max_examples=4,
    attention_pool_size=512,
):
    run_dir = Path(run_dir)
    output_dir = run_dir / "visualization"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path)
    available_seeds = _summary_seeds(summary)

    figures, matrices = _build_confusion_artifacts(
        summary,
        output_dir,
        primary_backbone,
        primary_recaller,
    )
    attention = {"type": "bert_classifier_cls_attention", "status": "skipped"}
    if not skip_attention:
        if attention_seed not in available_seeds:
            attention_seed = available_seeds[0]
        try:
            attention = generate_attention_artifact(
                summary,
                output_dir,
                seed=attention_seed,
                max_examples=attention_max_examples,
                pool_size=attention_pool_size,
            )
            figures.append(attention)
        except Exception as error:  # 可选分析失败时，定量图表仍要可用。
            attention = {
                "type": "bert_classifier_cls_attention",
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "seed": attention_seed,
            }

    manifest = {
        "schema_version": "visualization-v2",
        "status": "complete" if attention["status"] in {"complete", "skipped"} else "incomplete",
        "run_dir": str(run_dir),
        "official_split": True,
        "seeds": list(available_seeds),
        "primary_condition": {
            "backbone": primary_backbone,
            "recaller": primary_recaller,
            "attention_seed": attention_seed,
        },
        "status_labels": list(STATUS_NAMES),
        "figures": figures,
        "attention": attention,
        "matrices": matrices,
    }
    manifest_path = output_dir / "visualization_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, manifest


def main():
    parser = argparse.ArgumentParser(description="从已保存的正式实验结果生成错误分析可视化。")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--primary-backbone", choices=("bert", "medbert", "ehealth"), default="bert")
    parser.add_argument("--primary-recaller", choices=("bge", "bm25"), default="bge")
    parser.add_argument("--skip-attention", action="store_true")
    parser.add_argument("--attention-seed", type=int, default=42)
    parser.add_argument("--attention-max-examples", type=int, default=4)
    parser.add_argument("--attention-pool-size", type=int, default=512)
    args = parser.parse_args()
    manifest_path, manifest = generate_visualizations(
        args.run_dir,
        primary_backbone=args.primary_backbone,
        primary_recaller=args.primary_recaller,
        skip_attention=args.skip_attention,
        attention_seed=args.attention_seed,
        attention_max_examples=args.attention_max_examples,
        attention_pool_size=args.attention_pool_size,
    )
    print(json.dumps({
        "status": manifest["status"],
        "manifest": str(manifest_path),
        "figures": len(manifest["figures"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
