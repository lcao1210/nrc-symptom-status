"""生成BERT分类器的注意力可视化。

图中只涉及局部状态分类。注意力权重是诊断性证据，不能为完整的NER、标准化、
状态分类pipeline提供因果解释。
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.8,
})
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


STATUS_NAMES = {0: "absent", 1: "present", 2: "uncertain"}
ATTENTION_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "attention_blues",
    ("#ffffff", "#dceaf7", "#9dc5e5", "#4f91c7", "#1f5f99"),
)
ATTENTION_BORDER_COLOR = "#4f7faa"
CJK_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Noto Sans CJK TC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
)


def _read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def _write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _model_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_cjk_font():
    """返回一个已安装的CJK字体用于token标签，找不到则返回None。"""
    for family in CJK_FONT_CANDIDATES:
        try:
            path = font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return FontProperties(fname=path), family
    print(
        "WARNING: no CJK font was found for attention-token labels. "
        "Install Microsoft YaHei, SimHei, or Noto Sans CJK SC before rendering."
    )
    return None, None


def _normalize_rows(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _select_examples(records, model, tokenizer, device, max_examples):
    """按混淆类型和CLS质心挑选代表性错误样本。"""
    errors = []
    model.eval()
    for index, record in enumerate(records):
        encoded = tokenizer(
            record["context"],
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=256,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = model(
                **encoded,
                output_attentions=True,
                output_hidden_states=True,
                return_dict=True,
            )
        if output.attentions is None or output.hidden_states is None:
            raise RuntimeError("attention and hidden-state outputs are required")
        probabilities = torch.softmax(output.logits, dim=-1)[0]
        predicted = int(torch.argmax(probabilities).item())
        gold = int(record["label"])
        if predicted == gold:
            continue

        attention = output.attentions[-1][0, :, 0, :].mean(dim=0)
        length = int(encoded["attention_mask"][0].sum().item())
        token_ids = encoded["input_ids"][0, :length].detach().cpu().tolist()
        record_out = {
            "source_index": index,
            "dialogue_id": record.get("id"),
            "gold": gold,
            "gold_name": STATUS_NAMES.get(gold, str(gold)),
            "prediction": predicted,
            "prediction_name": STATUS_NAMES.get(predicted, str(predicted)),
            "correct": False,
            "predicted_probability": float(probabilities[predicted].item()),
            "cls_vector": output.hidden_states[-1][0, 0, :].detach().cpu().numpy().astype(float),
            "tokens": tokenizer.convert_ids_to_tokens(token_ids),
            "attention": attention[:length].detach().cpu().numpy().astype(float).tolist(),
        }
        errors.append(record_out)

    grouped = {}
    for item in errors:
        grouped.setdefault((item["gold"], item["prediction"]), []).append(item)
    group_order = sorted(grouped, key=lambda key: (-len(grouped[key]), key[0], key[1]))
    selected, used_dialogues, group_metadata = [], set(), []

    def ranked_group(group_key):
        group = grouped[group_key]
        vectors = _normalize_rows(np.asarray([item["cls_vector"] for item in group], dtype=float))
        center = _normalize_rows(vectors.mean(axis=0, keepdims=True))[0]
        distances = 1.0 - np.matmul(vectors, center)
        return sorted(zip(distances.tolist(), group), key=lambda pair: (pair[0], pair[1]["source_index"]))

    for group_key in group_order:
        candidate = next(
            ((float(distance), item) for distance, item in ranked_group(group_key)
             if item["dialogue_id"] not in used_dialogues),
            None,
        )
        if candidate is None:
            continue
        distance, item = candidate
        item = dict(item)
        item.pop("cls_vector", None)
        item["selection_group"] = {
            "gold": group_key[0],
            "prediction": group_key[1],
            "group_size": len(grouped[group_key]),
            "centroid_cosine_distance": distance,
        }
        selected.append(item)
        used_dialogues.add(item["dialogue_id"])
        group_metadata.append({
            "gold": group_key[0],
            "prediction": group_key[1],
            "group_size": len(grouped[group_key]),
            "selected_source_index": item["source_index"],
            "selected_dialogue_id": item["dialogue_id"],
            "centroid_cosine_distance": distance,
        })
        if len(selected) >= max_examples:
            break

    selected_indices = {item["source_index"] for item in selected}
    remaining = []
    for group_key in group_order:
        for distance, item in ranked_group(group_key):
            if item["source_index"] not in selected_indices:
                remaining.append((float(distance), item))
    for distance, item in sorted(remaining, key=lambda pair: (pair[0], pair[1]["source_index"])):
        if len(selected) >= max_examples:
            break
        if item["dialogue_id"] in used_dialogues:
            continue
        item = dict(item)
        item.pop("cls_vector", None)
        item["selection_group"] = {
            "gold": item["gold"],
            "prediction": item["prediction"],
            "group_size": len(grouped[(item["gold"], item["prediction"])]),
            "centroid_cosine_distance": distance,
        }
        selected.append(item)
        used_dialogues.add(item["dialogue_id"])

    relaxed = False
    if len(selected) < max_examples:
        relaxed = True
        for distance, item in sorted(remaining, key=lambda pair: (pair[0], pair[1]["source_index"])):
            if len(selected) >= max_examples:
                break
            if item["source_index"] in {x["source_index"] for x in selected}:
                continue
            item = dict(item)
            item.pop("cls_vector", None)
            item["selection_group"] = {
                "gold": item["gold"],
                "prediction": item["prediction"],
                "group_size": len(grouped[(item["gold"], item["prediction"])]),
                "centroid_cosine_distance": distance,
                "dialogue_deduplication_relaxed": True,
            }
            selected.append(item)

    metadata = {
        "strategy": "confusion-stratified normalized-CLS centroid with dialogue deduplication",
        "records_scanned": len(records),
        "error_records": len(errors),
        "groups": group_metadata,
        "group_order": [
            {"gold": key[0], "prediction": key[1], "size": len(grouped[key])}
            for key in group_order
        ],
        "dialogues_unique": len({item["dialogue_id"] for item in selected}) == len(selected),
        "dialogue_deduplication_relaxed": relaxed,
    }
    return selected[:max_examples], metadata


def _plot_examples(examples, output_path, seed, checkpoint, context_window):
    if not examples:
        return None
    cjk_font, cjk_font_name = _resolve_cjk_font()
    attention_maximum = max(
        float(np.max(np.asarray(example["attention"], dtype=float)))
        for example in examples
    )
    attention_norm = matplotlib.colors.Normalize(vmin=0.0, vmax=max(attention_maximum, 1e-12))
    figure, axes = plt.subplots(
        len(examples),
        1,
        figsize=(14, max(2.4 * len(examples), 3.0)),
        squeeze=False,
    )
    axes = axes[:, 0]
    for axis, example in zip(axes, examples):
        values = np.asarray(example["attention"], dtype=float)
        image = axis.imshow(
            values[None, :],
            aspect="auto",
            cmap=ATTENTION_CMAP,
            norm=attention_norm,
        )
        axis.set_facecolor("white")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(ATTENTION_BORDER_COLOR)
            spine.set_linewidth(0.9)
        tokens = [token.replace("##", "") for token in example["tokens"]]
        label_fontsize = 6 if len(tokens) <= 60 else 5
        axis.set_xticks(np.arange(len(tokens)))
        tick_labels = axis.set_xticklabels(
            tokens,
            rotation=0,
            ha="center",
            fontsize=label_fontsize,
            fontproperties=cjk_font,
        )
        for token, tick_label in zip(tokens, tick_labels):
            if token.startswith("[") and token.endswith("]"):
                tick_label.set_rotation(90)
        axis.set_yticks([])
        state = "correct" if example["correct"] else "error"
        axis.set_title(
            f"dialogue={example['dialogue_id']} | gold={example['gold_name']} | "
            f"pred={example['prediction_name']} | {state}",
            loc="left",
            fontsize=9,
        )
    figure.suptitle(
        f"BERT classifier final-layer [CLS] attention | seed={seed} | context window={context_window}",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.96))
    colorbar_axis = figure.add_axes((0.22, 0.035, 0.56, 0.015))
    colorbar = figure.colorbar(image, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Mean [CLS] attention weight", fontsize=7, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    colorbar.outline.set_edgecolor(ATTENTION_BORDER_COLOR)
    colorbar.outline.set_linewidth(0.8)
    output_path = Path(output_path)
    figure.savefig(output_path, dpi=600, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(figure)
    return cjk_font_name


def generate_attention_artifact(
    summary,
    output_dir,
    seed=42,
    max_examples=4,
    pool_size=512,
):
    """生成注意力图，并返回其在manifest中的条目。"""
    output_dir = Path(output_dir)
    pipeline = summary["pipelines"]["bert"]
    context_window = pipeline["selected_context_window"]
    seed_tag = f"seed-{seed:04d}"
    seed_record = pipeline["seed_runs"][seed_tag]
    checkpoint = Path(seed_record["classifiers"][str(context_window)]["checkpoint"])

    experiment_manifest = Path(summary["experiment_manifest"])
    data_path = experiment_manifest.parent / "classification" / f"cwl-{context_window}" / "official_dev.json"
    # 已完成运行的summary存的是相对项目根的路径，解析时不受调用方
    # 当前工作目录影响。
    project_root = output_dir.resolve().parents[2]
    if not checkpoint.is_absolute():
        checkpoint = project_root / checkpoint
    if not experiment_manifest.is_absolute():
        experiment_manifest = project_root / experiment_manifest
        data_path = experiment_manifest.parent / "classification" / f"cwl-{context_window}" / "official_dev.json"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Attention input data are missing: {data_path}. "
            "Use --metadata with an existing attention JSON, or restore the run data."
        )
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Classifier checkpoint is missing: {checkpoint}. "
            "A completed run may have removed checkpoints during cleanup; use --metadata "
            "for a redraw of an existing artifact."
        )
    records = _read_json(data_path)
    device = _model_device()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint), num_labels=3)
    model.to(device)
    examples, selection_metadata = _select_examples(
        records, model, tokenizer, device, max_examples
    )
    if not examples:
        raise RuntimeError("No official-development records are available for attention analysis")

    figure_path = output_dir / f"attention_cls_last_layer_seed-{seed:04d}.png"
    cjk_font_name = _plot_examples(examples, figure_path, seed, str(checkpoint), context_window)
    metadata_path = output_dir / f"attention_cls_last_layer_seed-{seed:04d}.json"
    metadata = {
        "type": "bert_classifier_cls_attention",
        "status": "complete",
        "seed": seed,
        "checkpoint": str(checkpoint),
        "data_path": str(data_path),
        "context_window": context_window,
        "selection": {
            "max_examples": max_examples,
            **selection_metadata,
        },
        "layer": "last",
        "head_reduction": "mean",
        "query": "CLS",
        "token_label_font": cjk_font_name,
        "examples": examples,
        "figure": str(figure_path),
    }
    _write_json(metadata_path, metadata)
    return {
        "type": metadata["type"],
        "status": metadata["status"],
        "seed": seed,
        "figure": str(figure_path),
        "metadata": str(metadata_path),
        "checkpoint": str(checkpoint),
        "data_path": str(data_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Use existing checkpoints to regenerate the BERT attention visualization."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Regenerate image formats from an existing attention JSON without loading a checkpoint.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=4)
    parser.add_argument(
        "--pool-size",
        type=int,
        default=512,
        help="Deprecated compatibility option; the full official-development split is scanned.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if args.metadata:
        metadata_path = Path(args.metadata)
        metadata = _read_json(metadata_path)
        examples = metadata.get("examples", [])
        if not examples:
            raise RuntimeError(f"No examples found in attention metadata: {metadata_path}")
        seed = int(metadata.get("seed", args.seed))
        output_path = run_dir / "visualization" / f"attention_cls_last_layer_seed-{seed:04d}.png"
        _plot_examples(
            examples,
            output_path,
            seed,
            metadata.get("checkpoint", "existing attention artifact"),
            metadata.get("context_window", "unknown"),
        )
        print(f"Attention visualization regenerated from metadata: {output_path}")
        return

    artifact = generate_attention_artifact(
        _read_json(run_dir / "summary.json"),
        run_dir / "visualization",
        seed=args.seed,
        max_examples=args.max_examples,
        pool_size=args.pool_size,
    )
    print(f"Attention visualization written to: {artifact['figure']}")
    print(f"Metadata written to: {artifact['metadata']}")


if __name__ == "__main__":
    main()
