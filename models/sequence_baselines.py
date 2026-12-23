"""LSTM、RCNN和TextCNN的统一序列基线实现。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from configs.datasets import add_dataset_argument, check_vocab_coverage, get_dataset, mappings_path
from utils.context import SUPERVISED_CONTEXT_MAX_CHARS, with_context_windows
from utils.device import get_device, to_device
from utils.metrics import aggregate_predictions, evaluate_global, evaluate_local
from utils.seed import set_seed


class Vocabulary:
    def __init__(self, tokens=None):
        self.tokens = tokens or {"[PAD]": 0, "[UNK]": 1}

    def build(self, texts):
        for text in texts:
            for character in text:
                self.tokens.setdefault(character, len(self.tokens))

    def encode(self, text, length):
        ids = [self.tokens.get(character, 1) for character in text[:length]]
        return ids + [0] * (length - len(ids))


class SentenceDataset(Dataset):
    def __init__(self, records, vocabulary, symptom_to_id, length):
        self.records = records
        self.vocabulary = vocabulary
        self.symptom_to_id = symptom_to_id
        self.length = length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        token_ids = torch.tensor(self.vocabulary.encode(record["input_text"], self.length), dtype=torch.long)
        labels = torch.zeros(len(self.symptom_to_id) * 3, dtype=torch.float)
        for symptom, status in zip(record.get("symptom_norm", []), record.get("symptom_type", [])):
            if symptom in self.symptom_to_id:
                labels[self.symptom_to_id[symptom] * 3 + int(status)] = 1
        target_start = torch.tensor(record.get("target_start", 0), dtype=torch.long)
        target_end = torch.tensor(record.get("target_end", self.length), dtype=torch.long)
        return token_ids, target_start, target_end, labels


class LSTMClassifier(nn.Module):
    def __init__(self, vocabulary_size, labels):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 300, padding_idx=0)
        self.encoder = nn.LSTM(300, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.5)
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(512, labels)

    def forward(self, token_ids, target_start=None, target_end=None):
        states, _ = self.encoder(self.embedding(token_ids))
        pooled = states.max(dim=1).values
        return self.output(self.dropout(pooled))


class RCNNClassifier(nn.Module):
    """用于序列分类的循环卷积网络。"""

    def __init__(self, vocabulary_size, labels):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 300, padding_idx=0)
        self.encoder = nn.LSTM(300, 256, batch_first=True, bidirectional=True)
        self.convolution = nn.Conv1d(300 + 512, 256, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(256, labels)

    def forward(self, token_ids, target_start=None, target_end=None):
        embeddings = self.embedding(token_ids)
        states, _ = self.encoder(embeddings)
        recurrent_features = torch.cat((embeddings, states), dim=-1).transpose(1, 2)
        features = torch.relu(self.convolution(recurrent_features))
        valid_tokens = token_ids.ne(0)
        features = features.masked_fill(~valid_tokens.unsqueeze(1), torch.finfo(features.dtype).min)
        pooled = features.max(dim=-1).values
        return self.output(self.dropout(pooled))


class TextCNNClassifier(nn.Module):
    def __init__(self, vocabulary_size, labels):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 300, padding_idx=0)
        self.convolutions = nn.ModuleList(nn.Conv1d(300, 256, kernel_size) for kernel_size in (3, 4, 5, 6, 7))
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Linear(256 * len(self.convolutions) * 2, labels)

    @staticmethod
    def masked_max(values, mask):
        masked_values = values.masked_fill(
            ~mask.unsqueeze(1), torch.finfo(values.dtype).min
        )
        pooled = masked_values.max(dim=-1).values
        has_values = mask.any(dim=-1, keepdim=True)
        return torch.where(has_values, pooled, torch.zeros_like(pooled))

    def forward(self, token_ids, target_start, target_end):
        embeddings = self.embedding(token_ids).transpose(1, 2)
        lengths = token_ids.ne(0).sum(dim=1)
        target_features, context_features = [], []
        for convolution in self.convolutions:
            features = torch.relu(convolution(embeddings))
            kernel_size = convolution.kernel_size[0]
            window_starts = torch.arange(features.size(-1), device=token_ids.device)
            window_ends = window_starts + kernel_size
            valid_windows = window_ends.unsqueeze(0) <= lengths.unsqueeze(1)

            strict_target = (
                valid_windows
                & (window_starts.unsqueeze(0) >= target_start.unsqueeze(1))
                & (window_ends.unsqueeze(0) <= target_end.unsqueeze(1))
            )
            overlapping_target = (
                valid_windows
                & (window_starts.unsqueeze(0) < target_end.unsqueeze(1))
                & (window_ends.unsqueeze(0) > target_start.unsqueeze(1))
            )
            # 目标turn很短时，可能没有窗口能完全落在目标内。此时改用
            # 与目标重叠的窗口作为安全回退，避免目标分支恒为零。
            target_mask = torch.where(
                strict_target.any(dim=1, keepdim=True), strict_target, overlapping_target
            )
            context_mask = valid_windows & ~target_mask
            target_features.append(self.masked_max(features, target_mask))
            context_features.append(self.masked_max(features, context_mask))

        pooled = torch.cat(target_features + context_features, dim=1)
        return self.output(self.dropout(pooled))


def build_model(architecture, vocabulary_size, labels):
    if architecture == "lstm":
        return LSTMClassifier(vocabulary_size, labels)
    if architecture == "rcnn":
        return RCNNClassifier(vocabulary_size, labels)
    if architecture == "textcnn":
        return TextCNNClassifier(vocabulary_size, labels)
    raise ValueError(f"不支持的序列基线：{architecture}")


def read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def predict_probabilities(model, loader, device):
    values = []
    model.eval()
    with torch.no_grad():
        for token_ids, target_start, target_end, _ in loader:
            values.extend(torch.sigmoid(
                model(token_ids.to(device), target_start.to(device), target_end.to(device))
            ).cpu().tolist())
    return np.asarray(values)


def decode_predictions(records, probabilities, id_to_symptom, threshold=0.5,
                       aggregator="max_confidence"):
    """解码句级预测，并按命名的置信度规则聚合。"""
    local_predictions = defaultdict(dict)
    aggregation_records = []
    for record, vector in zip(records, probabilities):
        turn_predictions = {}
        for symptom_id in range(len(id_to_symptom)):
            class_probabilities = [float(value) for value in vector[symptom_id * 3:(symptom_id + 1) * 3]]
            status_id = int(np.argmax(class_probabilities))
            confidence = class_probabilities[status_id]
            if confidence < threshold:
                continue
            symptom = id_to_symptom[str(symptom_id)]
            turn_predictions[symptom] = (str(status_id), confidence, class_probabilities)
        local_predictions[str(record["id"])][str(record["sentence_id"])] = {
            symptom: value[0] for symptom, value in turn_predictions.items()
        }
        aggregation_records.append({
            "id": str(record["id"]),
            "sentence_id": str(record["sentence_id"]),
            "norm": list(turn_predictions),
            "clf": [int(value[0]) for value in turn_predictions.values()],
            "prob": [value[1] for value in turn_predictions.values()],
            "probs": [value[2] for value in turn_predictions.values()],
        })

    return (
        {dialogue_id: dict(turns) for dialogue_id, turns in local_predictions.items()},
        aggregate_predictions(aggregation_records, threshold=threshold, strategy=aggregator),
    )


def load_vocab(args):
    """按 --dataset取映射表，顺带拦住与词表错配的数据文件。"""
    spec = get_dataset(args.dataset)
    symptom_to_id, id_to_symptom = read_json(mappings_path(spec))[:2]
    return spec, symptom_to_id, id_to_symptom


def decode_dialogues(records, probabilities, id_to_symptom, threshold=0.5):
    """向后兼容的对话级解码器，用于选择检查点。"""
    _, predictions = decode_predictions(records, probabilities, id_to_symptom, threshold)
    return predictions


def train(args):
    set_seed()
    device = get_device()
    spec, symptom_to_id, id_to_symptom = load_vocab(args)
    train_payload = read_json(args.train)
    validation_labels = read_json(args.validation_labels)
    check_vocab_coverage(train_payload, symptom_to_id, spec, "训练集")
    check_vocab_coverage(validation_labels, symptom_to_id, spec, "内部验证标注")
    train_records = with_context_windows(train_payload, args.context_radius)
    validation_records = with_context_windows(read_json(args.validation), args.context_radius)
    vocabulary = Vocabulary()
    vocabulary.build(record["input_text"] for record in train_records)
    train_loader = DataLoader(SentenceDataset(train_records, vocabulary, symptom_to_id, args.length), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(SentenceDataset(validation_records, vocabulary, symptom_to_id, args.length), batch_size=args.batch_size)
    model = to_device(build_model(args.architecture, len(vocabulary.tokens), len(symptom_to_id) * 3), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.BCEWithLogitsLoss()
    best_score = -1.0

    for epoch in range(args.epochs):
        model.train()
        for token_ids, target_start, target_end, labels in train_loader:
            loss = loss_function(
                model(token_ids.to(device), target_start.to(device), target_end.to(device)),
                labels.to(device),
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        probabilities = predict_probabilities(model, validation_loader, device)
        predictions = decode_dialogues(validation_records, probabilities, id_to_symptom)
        score = evaluate_global(predictions, read_json(args.validation_labels), symptom_to_id)["symptom_status"]["f1"]
        print(f"{args.architecture} Epoch {epoch + 1}, internal validation GSSI={score:.6f}")
        if score >= best_score:
            best_score = score
            Path(args.checkpoint).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), Path(args.checkpoint) / "model.pt")
            write_json(Path(args.checkpoint) / "metadata.json", {
                "architecture": args.architecture, "vocabulary": vocabulary.tokens, "length": args.length,
                "context_radius": args.context_radius,
                "labels": len(symptom_to_id) * 3, "validation_gssi": score,
            })

    metadata = read_json(Path(args.checkpoint) / "metadata.json")
    write_json(args.metrics, {"internal_validation_gssi": metadata["validation_gssi"], "architecture": args.architecture})


def evaluate(args):
    device = get_device()
    spec, symptom_to_id, id_to_symptom = load_vocab(args)
    check_vocab_coverage(read_json(args.labels), symptom_to_id, spec, "评测标注")
    metadata = read_json(Path(args.checkpoint) / "metadata.json")
    vocabulary = Vocabulary(metadata["vocabulary"])
    records = with_context_windows(read_json(args.input), metadata["context_radius"])
    loader = DataLoader(SentenceDataset(records, vocabulary, symptom_to_id, metadata["length"]), batch_size=args.batch_size)
    model = to_device(build_model(metadata["architecture"], len(vocabulary.tokens), metadata["labels"]), device)
    model.load_state_dict(torch.load(Path(args.checkpoint) / "model.pt", map_location=device))
    probabilities = predict_probabilities(model, loader, device)
    local_predictions, predictions = decode_predictions(
        records, probabilities, id_to_symptom, aggregator=args.aggregator
    )
    local_records = local_predictions_to_records(records, local_predictions)
    local_precision, local_recall, local_f1 = evaluate_local(
        local_records, records, symptom_to_id
    )
    global_metrics = evaluate_global(predictions, read_json(args.labels), symptom_to_id)
    metrics = {
        "local": {
            "precision": local_precision,
            "recall": local_recall,
            "f1": local_f1,
            "n_utterances": len(records),
            "nonempty_gold_utterances": sum(bool(record.get("symptom_norm", [])) for record in records),
            "excluded_empty_gold_utterances": sum(not record.get("symptom_norm", []) for record in records),
        },
        "global": global_metrics,
        "metric_contract": {
            "lssi": "local.f1",
            "gssi": "global.symptom_status.f1",
            "gsi": "global.symptom_only.f1",
        },
        "aggregation_rule": args.aggregator,
    }
    write_json(args.output, predictions)
    write_json(args.local_output, local_predictions)
    write_json(args.metrics, metrics)


def local_predictions_to_records(records, local_predictions):
    """保持共享LSSI评分器所需的句子记录顺序。"""
    return [
        {
            "id": str(record["id"]),
            "sentence_id": str(record["sentence_id"]),
            "norm": list(local_predictions.get(str(record["id"]), {}).get(str(record["sentence_id"]), {})),
            "clf": [int(status) for status in local_predictions.get(str(record["id"]), {}).get(str(record["sentence_id"]), {}).values()],
        }
        for record in records
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练或评估 LSTM、RCNN、TextCNN 序列基线。")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--architecture", choices=("lstm", "rcnn", "textcnn"), required=True)
    train_parser.add_argument("--train", required=True)
    train_parser.add_argument("--validation", required=True)
    train_parser.add_argument("--validation-labels", required=True)
    train_parser.add_argument("--checkpoint", required=True)
    train_parser.add_argument("--metrics", required=True)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--length", type=int, default=SUPERVISED_CONTEXT_MAX_CHARS)
    train_parser.add_argument("--context-radius", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    add_dataset_argument(train_parser)
    test_parser = subparsers.add_parser("evaluate")
    test_parser.add_argument("--checkpoint", required=True)
    test_parser.add_argument("--input", required=True)
    test_parser.add_argument("--labels", required=True)
    test_parser.add_argument("--output", required=True)
    test_parser.add_argument("--local-output", required=True)
    test_parser.add_argument("--metrics", required=True)
    test_parser.add_argument("--batch-size", type=int, default=64)
    test_parser.add_argument(
        "--aggregator",
        choices=("max_confidence", "latest_mention", "majority_vote", "mean_probability"),
        default="max_confidence",
    )
    add_dataset_argument(test_parser)
    arguments = parser.parse_args()
    train(arguments) if arguments.command == "train" else evaluate(arguments)
