"""可复现的IMCS-SR BERT-MLC与BERT-MTL参考基线。

本模块移植IMCS21-CBLUE随附发布的*模型族*，同时使用本项目
不可变的训练/内部验证/官方开发划分，以及统一的句级与对话级
指标。有意不导入、也不修改``task2/``：下载的官方源码保留为
可审计的参考实现。

Metric contract
---------------
``evaluate``从turn级标准化症状--状态集合计算LSSI，从对话级
聚合计算GSSI/GSI。官方评测脚本仍保留在``task2/``，供独立的
基准复现研究使用。
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer

from configs.datasets import check_vocab_coverage, get_dataset
from configs.model_config import get_model_path
from utils.context import build_context_window
from utils.device import get_device
from utils.metrics import aggregate_predictions, evaluate_global, evaluate_local, local_prediction_records
from utils.seed import set_seed


ARCHITECTURES = ("bert_mlc", "bert_mtl")
BIO2ID = {"PAD": 0, "O": 1, "B-Symptom": 2, "I-Symptom": 3}
ID2BIO = {value: key for key, value in BIO2ID.items()}


def read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def get_mappings(path):
    symptom_to_id, id_to_symptom, _, _, status_to_id, id_to_status = read_json(path)
    return symptom_to_id, id_to_symptom, status_to_id, id_to_status


def dialogue_context(dialogue, index, radius):
    """构建各监督基线共用的固定槽位上下文。"""
    return build_context_window(dialogue, index, radius)


def character_bio_tags(turn):
    tags = ["O"] * len(turn["sentence"])
    labels = turn.get("BIO_label", "").split()
    for index, label in enumerate(labels[:len(tags)]):
        if label == "B-Symptom":
            tags[index] = "B-Symptom"
        elif label == "I-Symptom":
            tags[index] = "I-Symptom"
    return tags


def make_mlc_records(dialogues, symptom_to_id, status_to_id, context_radius, positive_weight):
    records = []
    for dialogue_id, sample in dialogues.items():
        for index, turn in enumerate(sample["dialogue"]):
            labels = []
            for symptom, status in turn.get("local_implicit_info", {}).items():
                if symptom in symptom_to_id and str(status) in status_to_id:
                    labels.append(symptom_to_id[symptom] * len(status_to_id) + status_to_id[str(status)])
            records.append({
                "id": str(dialogue_id),
                "sentence_id": str(turn["sentence_id"]),
                "text": dialogue_context(sample["dialogue"], index, context_radius),
                "labels": labels,
                "weight": float(positive_weight if labels else 1.0),
            })
    return records


def make_mtl_records(dialogues, symptom_to_id, status_to_id, context_radius):
    """生成带字符对齐BIO标签的目标turn MTL记录。

    原始MTL实现构建局部对话窗口，却对所有邻近turn施加标签，
    推理时又只保留目标turn。为使参考实现端到端有效，此适配器
    保留局部窗口作为输入，但只监督和解码其中的目标turn。
    """
    records = []
    for dialogue_id, sample in dialogues.items():
        for index, turn in enumerate(sample["dialogue"]):
            if len(turn.get("symptom_norm", [])) != len(turn.get("symptom_type", [])):
                raise ValueError(
                    f"Inconsistent symptom labels for dialogue {dialogue_id}, turn {turn['sentence_id']}"
                )
            parts = dialogue_context(sample["dialogue"], index, context_radius).split("[SEP]")
            target_part_index = context_radius
            delimiter = "[SEP]"
            target_prefix = delimiter.join(parts[:target_part_index])
            target_start = len(target_prefix) + len(delimiter) + len(f"{str(turn['speaker'])[0]}:")
            target_end = target_start + len(turn["sentence"])
            full_text = delimiter.join(parts)
            full_bio_tags = ["O"] * len(full_text)
            target_bio_tags = character_bio_tags(turn)
            if len(bio_spans(target_bio_tags)) != len(turn.get("symptom_norm", [])):
                raise ValueError(
                    f"BIO span count does not match symptom labels for dialogue {dialogue_id}, turn {turn['sentence_id']}"
                )
            full_bio_tags[target_start:target_end] = target_bio_tags
            chunks = []
            for symptom, status in zip(turn.get("symptom_norm", []), turn.get("symptom_type", [])):
                if symptom not in symptom_to_id or str(status) not in status_to_id:
                    raise KeyError(
                        f"Unmapped symptom or status for dialogue {dialogue_id}, turn {turn['sentence_id']}: "
                        f"{symptom!r}, {status!r}"
                    )
                # 源标注可能含重复的规范化词；一一对应的出现顺序以
                # BIO跨度为准。
                chunks.append((symptom_to_id[symptom], status_to_id[str(status)]))
            records.append({
                "id": str(dialogue_id),
                "sentence_id": str(turn["sentence_id"]),
                "text": full_text,
                "bio_tags": full_bio_tags,
                "chunk_labels": chunks,
                "target_bounds": (target_start, target_end),
            })
    return records


class MLCDataset(Dataset):
    def __init__(self, records, tokenizer, max_length, label_count):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_count = label_count

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        encoded = self.tokenizer(
            record["text"], truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        labels = torch.zeros(self.label_count, dtype=torch.float)
        for label in record.get("labels", []):
            labels[int(label)] = 1.0
        return {
            "inputs": {key: value.squeeze(0) for key, value in encoded.items()},
            "labels": labels,
            "id": record["id"],
            "sentence_id": record["sentence_id"],
        }


def mlc_collate(batch):
    return {
        "inputs": {key: torch.stack([row["inputs"][key] for row in batch]) for key in batch[0]["inputs"]},
        "labels": torch.stack([row["labels"] for row in batch]),
        "ids": [row["id"] for row in batch],
        "sentence_ids": [row["sentence_id"] for row in batch],
    }


class BertMLC(nn.Module):
    def __init__(self, model_path, label_count):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, label_count)

    def forward(self, inputs):
        hidden = self.encoder(**inputs).last_hidden_state[:, 0]
        return self.classifier(hidden)


class MTLDataset(Dataset):
    def __init__(self, records, tokenizer, max_length):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        encoded = self.tokenizer(
            record["text"], truncation=True, max_length=self.max_length,
            padding="max_length", return_offsets_mapping=True, return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").squeeze(0).tolist()
        char_tags = record.get("bio_tags", [])
        bio_labels = []
        char_to_token = {}
        for token_index, (start, end) in enumerate(offsets):
            if start == end or start >= len(char_tags):
                bio_labels.append(BIO2ID["PAD"])
                continue
            for char_index in range(start, min(end, len(char_tags))):
                char_to_token[char_index] = token_index
            span_tags = char_tags[start:min(end, len(char_tags))]
            if "B-Symptom" in span_tags:
                bio_labels.append(BIO2ID["B-Symptom"])
            elif "I-Symptom" in span_tags:
                bio_labels.append(BIO2ID["I-Symptom"])
            else:
                bio_labels.append(BIO2ID["O"])

        spans = bio_spans(char_tags)
        chunk_targets = []
        for (start, end), labels in zip(spans, record.get("chunk_labels", [])):
            if start in char_to_token and end - 1 in char_to_token:
                chunk_targets.append((char_to_token[start], char_to_token[end - 1], *labels))
        return {
            "inputs": {key: value.squeeze(0) for key, value in encoded.items()},
            "bio_labels": torch.tensor(bio_labels, dtype=torch.long),
            "chunks": chunk_targets,
            "offsets": offsets,
            "target_bounds": record.get("target_bounds", (0, len(record["text"]))),
            "id": record["id"],
            "sentence_id": record["sentence_id"],
        }


def mtl_collate(batch):
    return {
        "inputs": {key: torch.stack([row["inputs"][key] for row in batch]) for key in batch[0]["inputs"]},
        "bio_labels": torch.stack([row["bio_labels"] for row in batch]),
        "chunks": [row["chunks"] for row in batch],
        "offsets": [row["offsets"] for row in batch],
        "target_bounds": [row["target_bounds"] for row in batch],
        "ids": [row["id"] for row in batch],
        "sentence_ids": [row["sentence_id"] for row in batch],
    }


def bio_spans(tags):
    spans, start = [], None
    for index, tag in enumerate(tags):
        if tag == "B-Symptom":
            if start is not None:
                spans.append((start, index))
            start = index
        elif tag != "I-Symptom" and start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def decoded_bio_spans(tags, offsets):
    spans, start, end = [], None, None
    for tag, offset in zip(tags, offsets):
        char_start, char_end = int(offset[0]), int(offset[1])
        if char_start == char_end:
            continue
        if tag == BIO2ID["B-Symptom"]:
            if start is not None:
                spans.append((start, end))
            start, end = char_start, char_end
        elif tag == BIO2ID["I-Symptom"] and start is not None and char_start == end:
            end = char_end
        else:
            if start is not None:
                spans.append((start, end))
            start, end = None, None
    if start is not None:
        spans.append((start, end))
    return spans


class BertMTL(nn.Module):
    def __init__(self, model_path, symptom_count, status_count):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path)
        dimension = self.encoder.config.hidden_size
        self.bio_classifier = nn.Linear(dimension, len(BIO2ID))
        self.symptom_classifier = nn.Linear(dimension, symptom_count)
        self.status_classifier = nn.Linear(dimension, status_count)

    def forward(self, inputs):
        return self.encoder(**inputs).last_hidden_state


def mtl_losses(model, hidden, bio_labels, chunks, device):
    bio_logits = model.bio_classifier(hidden)
    bio_loss = nn.functional.cross_entropy(
        bio_logits.reshape(-1, len(BIO2ID)), bio_labels.reshape(-1), ignore_index=BIO2ID["PAD"]
    )
    features, symptom_targets, status_targets = [], [], []
    for row, row_chunks in enumerate(chunks):
        for start, end, symptom, status in row_chunks:
            features.append(hidden[row, start:end + 1].mean(dim=0))
            symptom_targets.append(symptom)
            status_targets.append(status)
    if not features:
        return bio_loss, bio_logits
    features = torch.stack(features)
    symptom_loss = nn.functional.cross_entropy(
        model.symptom_classifier(features), torch.tensor(symptom_targets, dtype=torch.long, device=device)
    )
    status_loss = nn.functional.cross_entropy(
        model.status_classifier(features), torch.tensor(status_targets, dtype=torch.long, device=device)
    )
    return bio_loss + symptom_loss + status_loss, bio_logits


def decode_mlc(model, loader, device, id_to_symptom, id_to_status, threshold, aggregator):
    local = defaultdict(dict)
    aggregation_records = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
            probabilities = torch.sigmoid(model(inputs)).cpu().numpy()
            for row, vector in enumerate(probabilities):
                predicted = {}
                for symptom_id in range(len(id_to_symptom)):
                    class_probabilities = [float(value) for value in vector[
                        symptom_id * len(id_to_status):(symptom_id + 1) * len(id_to_status)
                    ]]
                    status_id = int(np.argmax(class_probabilities))
                    confidence = class_probabilities[status_id]
                    if confidence < threshold:
                        continue
                    symptom = id_to_symptom[str(symptom_id)]
                    predicted[symptom] = (id_to_status[str(status_id)], confidence, class_probabilities)
                local[batch["ids"][row]][batch["sentence_ids"][row]] = {
                    symptom: value[0] for symptom, value in predicted.items()
                }
                aggregation_records.append({
                    "id": batch["ids"][row], "sentence_id": batch["sentence_ids"][row],
                    "norm": list(predicted),
                    "clf": [int(value[0]) for value in predicted.values()],
                    "prob": [value[1] for value in predicted.values()],
                    "probs": [value[2] for value in predicted.values()],
                })
    return local, aggregate_predictions(aggregation_records, threshold=threshold, strategy=aggregator)


def decode_mtl(model, loader, device, id_to_symptom, id_to_status, threshold, aggregator):
    local = defaultdict(dict)
    aggregation_records = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
            hidden = model(inputs)
            bio_predictions = model.bio_classifier(hidden).argmax(dim=-1).cpu().tolist()
            for row, tags in enumerate(bio_predictions):
                predicted = {}
                target_start, target_end = batch["target_bounds"][row]
                for start, end in decoded_bio_spans(tags, batch["offsets"][row]):
                    if start < target_start or end > target_end:
                        continue
                    token_indices = [
                        token_index for token_index, offset in enumerate(batch["offsets"][row])
                        if int(offset[0]) >= start and int(offset[1]) <= end and int(offset[0]) != int(offset[1])
                    ]
                    if not token_indices:
                        continue
                    feature = hidden[row, token_indices].mean(dim=0, keepdim=True)
                    symptom = id_to_symptom[str(int(model.symptom_classifier(feature).argmax(dim=-1).item()))]
                    class_probabilities = torch.softmax(
                        model.status_classifier(feature), dim=-1
                    ).squeeze(0).cpu().tolist()
                    status_id = int(np.argmax(class_probabilities))
                    confidence = float(class_probabilities[status_id])
                    previous = predicted.get(symptom)
                    if previous is None or confidence > previous[1]:
                        predicted[symptom] = (id_to_status[str(status_id)], confidence, class_probabilities)
                local[batch["ids"][row]][batch["sentence_ids"][row]] = {
                    symptom: value[0] for symptom, value in predicted.items()
                }
                aggregation_records.append({
                    "id": batch["ids"][row], "sentence_id": batch["sentence_ids"][row],
                    "norm": list(predicted),
                    "clf": [int(value[0]) for value in predicted.values()],
                    "prob": [value[1] for value in predicted.values()],
                    "probs": [value[2] for value in predicted.values()],
                })
    # 原始MTL基线在BIO解码后没有置信度拒绝：每个解码出的跨度
    # 都会得到一个状态。此处保留该协议，仅在对话级聚合规则之间
    # 选择时使用状态softmax。
    return local, aggregate_predictions(aggregation_records, threshold=0.0, strategy=aggregator)


def save_checkpoint(path, architecture, model, tokenizer, metadata):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    tokenizer.save_pretrained(path / "tokenizer")
    write_json(path / "metadata.json", {"architecture": architecture, **metadata})


def load_checkpoint(path, device):
    path = Path(path)
    metadata = read_json(path / "metadata.json")
    architecture = metadata["architecture"]
    if architecture == "bert_mlc":
        model = BertMLC(metadata["model_path"], metadata["label_count"])
    else:
        model = BertMTL(metadata["model_path"], metadata["symptom_count"], metadata["status_count"])
    model.load_state_dict(torch.load(path / "model.pt", map_location=device))
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", use_fast=True)
    return model.to(device), tokenizer, metadata


def build_loaders(architecture, train_data, validation_data, tokenizer, mappings, args):
    symptom_to_id, _, status_to_id, _ = mappings
    if architecture == "bert_mlc":
        label_count = len(symptom_to_id) * len(status_to_id)
        train_records = make_mlc_records(train_data, symptom_to_id, status_to_id, args.context_radius, args.positive_weight)
        validation_records = make_mlc_records(validation_data, symptom_to_id, status_to_id, args.context_radius, args.positive_weight)
        train_set = MLCDataset(train_records, tokenizer, args.max_length, label_count)
        validation_set = MLCDataset(validation_records, tokenizer, args.max_length, label_count)
        sampler = WeightedRandomSampler(
            [record["weight"] for record in train_records], num_samples=len(train_records), replacement=True
        )
        return (
            DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, collate_fn=mlc_collate),
            DataLoader(validation_set, batch_size=args.batch_size, shuffle=False, collate_fn=mlc_collate),
            train_records,
            validation_records,
        )
    train_records = make_mtl_records(train_data, symptom_to_id, status_to_id, args.context_radius)
    validation_records = make_mtl_records(validation_data, symptom_to_id, status_to_id, args.context_radius)
    return (
        DataLoader(MTLDataset(train_records, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=mtl_collate),
        DataLoader(MTLDataset(validation_records, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=False, collate_fn=mtl_collate),
        train_records,
        validation_records,
    )


def predict_global(architecture, model, loader, device, id_to_symptom, id_to_status, threshold,
                   aggregator="max_confidence"):
    if architecture == "bert_mlc":
        return decode_mlc(model, loader, device, id_to_symptom, id_to_status, threshold, aggregator)
    return decode_mtl(model, loader, device, id_to_symptom, id_to_status, threshold, aggregator)


def train(args):
    set_seed()
    device = get_device()
    mappings = get_mappings(args.mappings)
    symptom_to_id, id_to_symptom, status_to_id, id_to_status = mappings
    model_path = get_model_path(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("BERT-MTL requires a fast tokenizer with offset mappings")
    train_data, validation_data = read_json(args.train), read_json(args.validation)
    spec = get_dataset()
    check_vocab_coverage(train_data, symptom_to_id, spec, "训练集")
    check_vocab_coverage(validation_data, symptom_to_id, spec, "内部验证标注")
    train_loader, validation_loader, train_records, validation_records = build_loaders(
        args.architecture, train_data, validation_data, tokenizer, mappings, args
    )
    if args.architecture == "bert_mlc":
        model = BertMLC(model_path, len(symptom_to_id) * len(status_to_id)).to(device)
    else:
        model = BertMTL(model_path, len(symptom_to_id), len(status_to_id)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_gssi = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_values = []
        for batch in train_loader:
            inputs = {key: value.to(device) for key, value in batch["inputs"].items()}
            if args.architecture == "bert_mlc":
                loss = nn.functional.binary_cross_entropy_with_logits(model(inputs), batch["labels"].to(device))
            else:
                hidden = model(inputs)
                if epoch <= args.ner_warmup_epochs:
                    loss = nn.functional.cross_entropy(
                        model.bio_classifier(hidden).reshape(-1, len(BIO2ID)),
                        batch["bio_labels"].to(device).reshape(-1), ignore_index=BIO2ID["PAD"],
                    )
                else:
                    loss, _ = mtl_losses(model, hidden, batch["bio_labels"].to(device), batch["chunks"], device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            loss_values.append(float(loss.item()))

        _, validation_predictions = predict_global(
            args.architecture, model, validation_loader, device, id_to_symptom, id_to_status, args.threshold
        )
        validation_metrics = evaluate_global(validation_predictions, validation_data, symptom_to_id)
        gssi = validation_metrics["symptom_status"]["f1"]
        history.append({"epoch": epoch, "mean_train_loss": float(np.mean(loss_values)), "internal_validation": validation_metrics})
        print(f"{args.architecture} epoch {epoch}: internal validation GSSI={gssi:.6f}")
        if gssi >= best_gssi:
            best_gssi = gssi
            save_checkpoint(args.checkpoint, args.architecture, model, tokenizer, {
                "model_name": args.model_name,
                "model_path": model_path,
                "max_length": args.max_length,
                "context_radius": args.context_radius,
                "threshold": args.threshold,
                "positive_weight": args.positive_weight,
                "ner_warmup_epochs": args.ner_warmup_epochs,
                "label_count": len(symptom_to_id) * len(status_to_id),
                "symptom_count": len(symptom_to_id),
                "status_count": len(status_to_id),
                "best_internal_validation_gssi": best_gssi,
                "selection_metric": "unified_gssi",
                "seed": int(os.environ.get("SEED", "42")),
            })

    write_json(args.metrics, {
        "architecture": args.architecture,
        "seed": int(os.environ.get("SEED", "42")),
        "data": {"train": args.train, "internal_validation": args.validation},
        "records": {"train_turns": len(train_records), "internal_validation_turns": len(validation_records)},
        "selection_metric": "unified_gssi",
        "best_internal_validation_gssi": best_gssi,
        "epochs": history,
    })


def evaluate(args):
    device = get_device()
    symptom_to_id, id_to_symptom, status_to_id, id_to_status = get_mappings(args.mappings)
    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device)
    labels = read_json(args.labels)
    check_vocab_coverage(labels, symptom_to_id, get_dataset(), "评测标注")
    if metadata["architecture"] == "bert_mlc":
        records = make_mlc_records(labels, symptom_to_id, status_to_id, metadata["context_radius"], metadata["positive_weight"])
        loader = DataLoader(
            MLCDataset(records, tokenizer, metadata["max_length"], metadata["label_count"]),
            batch_size=args.batch_size, shuffle=False, collate_fn=mlc_collate,
        )
    else:
        records = make_mtl_records(labels, symptom_to_id, status_to_id, metadata["context_radius"])
        loader = DataLoader(
            MTLDataset(records, tokenizer, metadata["max_length"]),
            batch_size=args.batch_size, shuffle=False, collate_fn=mtl_collate,
        )
    local_predictions, global_predictions = predict_global(
        metadata["architecture"], model, loader, device, id_to_symptom, id_to_status,
        metadata["threshold"], args.aggregator
    )
    local_records = local_prediction_records(local_predictions, labels)
    local_precision, local_recall, local_f1 = evaluate_local(local_records, [
        {
            "symptom_norm": turn.get("symptom_norm", []),
            "symptom_type": turn.get("symptom_type", []),
        }
        for dialogue in labels.values()
        for turn in dialogue["dialogue"]
    ], symptom_to_id)
    unified_metrics = {
        "lssi": {
            "precision": local_precision,
            "recall": local_recall,
            "f1": local_f1,
            "n_utterances": len(local_records),
            "nonempty_gold_utterances": sum(bool(turn.get("symptom_norm", []))
                                           for dialogue in labels.values()
                                           for turn in dialogue["dialogue"]),
            "excluded_empty_gold_utterances": sum(not turn.get("symptom_norm", [])
                                                 for dialogue in labels.values()
                                                 for turn in dialogue["dialogue"]),
        },
        **evaluate_global(global_predictions, labels, symptom_to_id),
    }
    write_json(args.output, global_predictions)
    write_json(args.local_output, local_predictions)
    write_json(args.metrics, {
        "architecture": metadata["architecture"],
        "seed": metadata["seed"],
        "checkpoint": str(args.checkpoint),
        "data": {"official_development": args.labels},
        "unified_metrics": unified_metrics,
        "metric_contract": {
            "lssi": "unified_metrics.lssi.f1",
            "gssi": "unified_metrics.symptom_status.f1",
            "gsi": "unified_metrics.symptom_only.f1",
        },
        "aggregation_rule": args.aggregator,
    })


def main():
    parser = argparse.ArgumentParser(description="IMCS21-CBLUE BERT-MLC/BERT-MTL compatible reference baselines")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    train_parser.add_argument("--model-name", default="bert")
    train_parser.add_argument("--train", required=True)
    train_parser.add_argument("--validation", required=True)
    train_parser.add_argument("--checkpoint", required=True)
    train_parser.add_argument("--metrics", required=True)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--max-length", type=int, default=256)
    train_parser.add_argument("--learning-rate", type=float, default=1e-5)
    train_parser.add_argument("--context-radius", type=int, default=None)
    train_parser.add_argument("--positive-weight", type=float, default=20.0)
    train_parser.add_argument("--threshold", type=float, default=0.5)
    train_parser.add_argument("--ner-warmup-epochs", type=int, default=5)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--mappings", required=True)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--labels", required=True)
    evaluate_parser.add_argument("--mappings", required=True)
    evaluate_parser.add_argument("--output", required=True)
    evaluate_parser.add_argument("--local-output", required=True)
    evaluate_parser.add_argument("--metrics", required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=64)
    evaluate_parser.add_argument(
        "--aggregator",
        choices=("max_confidence", "latest_mention", "majority_vote", "mean_probability"),
        default="max_confidence",
    )
    args = parser.parse_args()

    if args.command == "train":
        if args.epochs is None:
            args.epochs = 30 if args.architecture == "bert_mlc" else 20
        if args.context_radius is None:
            args.context_radius = 3
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
