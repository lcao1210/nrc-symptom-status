"""统一的BERT-BIO和BERT-CRF NER组件对比实验。

这两个模型只用于验证NER head的选择，不接入主pipeline。训练、内部验证、
官方开发集评估和严格跨度指标与GlobalPointer使用同一份``sr``数据。
"""

import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchcrf import CRF
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

from configs.model_config import SequenceNERHparams as hp, get_model_path
from utils.device import get_device
from utils.seed import set_seed


ARCHITECTURES = ("bert_bio", "bert_crf")
LABEL2ID = {"O": 0, "B": 1, "I": 2}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}


def read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def character_tags(record):
    """将字符级半开区间症状边界转换为BIO标签。"""
    tags = ["O"] * len(record["sentence"])
    for span in record.get("symptom_idx", []):
        start, end = int(span[0]), int(span[1])
        if start >= end or start >= len(tags):
            continue
        end = min(end, len(tags))
        tags[start] = "B"
        for index in range(start + 1, end):
            tags[index] = "I"
    return tags


class SequenceNERDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


class BatchCollator:
    def __init__(self, tokenizer, max_length):
        if not tokenizer.is_fast:
            raise ValueError("BERT-BIO/BERT-CRF 需要支持 offset mapping 的快速 tokenizer")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, records):
        texts = [record["sentence"] for record in records]
        encoded = self.tokenizer(
            texts,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
            padding="longest",
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        labels = []
        for record, token_offsets in zip(records, offsets):
            char_labels = character_tags(record)
            token_labels = []
            for start, end in token_offsets:
                if start == end or start >= len(char_labels):
                    token_labels.append(-100)
                    continue
                end = min(end, len(char_labels))
                tags = char_labels[start:end]
                if "B" in tags:
                    token_labels.append(LABEL2ID["B"])
                elif "I" in tags:
                    token_labels.append(LABEL2ID["I"])
                else:
                    token_labels.append(LABEL2ID["O"])
            labels.append(token_labels)
        return encoded, torch.tensor(labels, dtype=torch.long), records, offsets


class SequenceNERModel(nn.Module):
    def __init__(self, architecture, model_path):
        super().__init__()
        self.architecture = architecture
        if architecture == "bert_bio":
            self.token_classifier = AutoModelForTokenClassification.from_pretrained(
                model_path,
                num_labels=len(LABEL2ID),
                id2label=ID2LABEL,
                label2id=LABEL2ID,
            )
            self.encoder = None
            self.dropout = None
            self.classifier = None
            self.crf = None
        elif architecture == "bert_crf":
            self.encoder = AutoModel.from_pretrained(model_path)
            self.dropout = nn.Dropout(0.1)
            self.classifier = nn.Linear(self.encoder.config.hidden_size, len(LABEL2ID))
            self.crf = CRF(len(LABEL2ID), batch_first=True)
            self.token_classifier = None
        else:
            raise ValueError(f"不支持的 NER 架构：{architecture}")

    def emissions(self, inputs):
        if self.token_classifier is not None:
            return self.token_classifier(**inputs).logits
        hidden = self.encoder(**inputs).last_hidden_state
        return self.classifier(self.dropout(hidden))

    def loss_and_logits(self, inputs, labels):
        if self.token_classifier is not None:
            output = self.token_classifier(**inputs, labels=labels)
            return output.loss, output.logits

        mask = inputs["attention_mask"].bool() & labels.ne(-100)
        nonempty = mask.any(dim=1)
        if not nonempty.any():
            return self.classifier.weight.sum() * 0, self.classifier.weight.new_zeros((*labels.shape, len(LABEL2ID)))
        emissions = self.emissions(inputs)
        clean_labels = labels.masked_fill(~mask, 0)
        loss = -self.crf(emissions[nonempty], clean_labels[nonempty], mask=mask[nonempty], reduction="mean")
        return loss, emissions

    def decode(self, inputs, labels):
        mask = inputs["attention_mask"].bool() & labels.ne(-100)
        nonempty = mask.any(dim=1)
        if not nonempty.any():
            return [[] for _ in labels]
        emissions = self.emissions(inputs)
        if self.crf is not None:
            decoded = iter(self.crf.decode(emissions[nonempty], mask=mask[nonempty]))
            return [next(decoded) if valid else [] for valid in nonempty.tolist()]
        return [row[valid].argmax(dim=-1).tolist() for row, valid in zip(emissions, mask)]


def spans_from_tags(tags, offsets):
    spans = []
    current_start = None
    current_end = None
    for tag, offset in zip(tags, offsets):
        start, end = int(offset[0]), int(offset[1])
        if start == end:
            continue
        label = ID2LABEL.get(int(tag), "O")
        if label == "B":
            if current_start is not None:
                spans.append((current_start, current_end))
            current_start, current_end = start, end
        elif label == "I":
            # 将非法的起始I标签或不连续的I区间视为新实体，
            # 使解码过程遵循通常的BIO约定。
            if current_start is None or start != current_end:
                if current_start is not None:
                    spans.append((current_start, current_end))
                current_start, current_end = start, end
            else:
                current_end = end
        else:
            if current_start is not None:
                spans.append((current_start, current_end))
            current_start, current_end = None, None
    if current_start is not None:
        spans.append((current_start, current_end))
    return spans


def is_tokenizable_span(span, offsets):
    valid_starts = {int(start) for start, end in offsets if start != end}
    valid_ends = {int(end) for start, end in offsets if start != end}
    return int(span[0]) in valid_starts and int(span[1]) in valid_ends


def evaluate_model(model, loader, device):
    model.eval()
    predicted_spans, gold_spans = set(), set()
    prediction_records = []
    tokenizable_gold_spans = 0
    dropped_gold_spans = 0
    sample_offset = 0
    with torch.no_grad():
        for inputs, labels, records, offsets in loader:
            inputs = {key: value.to(device) for key, value in inputs.items()}
            decoded = model.decode(inputs, labels.to(device))
            attention = inputs["attention_mask"].bool().cpu().tolist()
            for batch_index, record in enumerate(records):
                valid_count = sum(attention[batch_index])
                valid_offsets = offsets[batch_index][:valid_count]
                predicted = spans_from_tags(decoded[batch_index], valid_offsets)
                gold = [
                    (int(span[0]), int(span[1]))
                    for span in record.get("symptom_idx", [])
                    if int(span[0]) < int(span[1])
                ]
                predicted_spans.update((sample_offset + batch_index, *span) for span in predicted)
                gold_spans.update((sample_offset + batch_index, *span) for span in gold)
                for span in gold:
                    if is_tokenizable_span(span, valid_offsets):
                        tokenizable_gold_spans += 1
                    else:
                        dropped_gold_spans += 1
                prediction_records.append({
                    "id": record.get("id"),
                    "sentence_id": record.get("sentence_id"),
                    "predicted_spans": [list(span) for span in predicted],
                    "gold_spans": [list(span) for span in gold],
                })
            sample_offset += len(records)

    true_positive = len(predicted_spans & gold_spans)
    precision = true_positive / len(predicted_spans) if predicted_spans else 0.0
    recall = true_positive / len(gold_spans) if gold_spans else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_examples": sample_offset,
        "gold_spans": len(gold_spans),
        "tokenizable_gold_spans": tokenizable_gold_spans,
        "dropped_gold_spans": dropped_gold_spans,
    }, prediction_records


def save_checkpoint(model, tokenizer, checkpoint, architecture, model_name, max_length):
    checkpoint = Path(checkpoint)
    checkpoint.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(checkpoint)
    metadata = {
        "architecture": architecture,
        "model_name": model_name,
        "max_length": max_length,
        "num_labels": len(LABEL2ID),
    }
    if architecture == "bert_bio":
        model.token_classifier.save_pretrained(checkpoint)
    else:
        encoder_path = checkpoint / "encoder"
        model.encoder.save_pretrained(encoder_path)
        torch.save(model.state_dict(), checkpoint / "model.pt")
    write_json(checkpoint / "sequence_ner_config.json", metadata)


def load_checkpoint(checkpoint, device):
    checkpoint = Path(checkpoint)
    metadata = read_json(checkpoint / "sequence_ner_config.json")
    architecture = metadata["architecture"]
    if architecture == "bert_bio":
        model = SequenceNERModel(architecture, checkpoint)
    else:
        model = SequenceNERModel(architecture, checkpoint / "encoder")
        model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=device))
    return model.to(device), metadata


def train(args):
    set_seed()
    device = get_device()
    model_path = get_model_path(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    train_records = read_json(args.train)
    validation_records = read_json(args.validation)
    official_records = read_json(args.official)
    collator = BatchCollator(tokenizer, args.max_length)
    train_loader = DataLoader(
        SequenceNERDataset(train_records), batch_size=args.batch_size, shuffle=True, collate_fn=collator
    )
    validation_loader = DataLoader(
        SequenceNERDataset(validation_records), batch_size=args.batch_size, shuffle=False, collate_fn=collator
    )
    model = SequenceNERModel(args.architecture, model_path).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    best_f1 = -1.0
    for epoch in range(args.epochs):
        model.train()
        for inputs, labels, _, _ in train_loader:
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            loss, _ = model.loss_and_logits(inputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
        validation_metrics, _ = evaluate_model(model, validation_loader, device)
        print(f"{args.architecture} Epoch {epoch + 1}, internal validation exact-span F1={validation_metrics['f1']:.6f}")
        if validation_metrics["f1"] >= best_f1:
            best_f1 = validation_metrics["f1"]
            save_checkpoint(model, tokenizer, args.checkpoint, args.architecture, args.model_name, args.max_length)

    model, _ = load_checkpoint(args.checkpoint, device)
    official_loader = DataLoader(
        SequenceNERDataset(official_records), batch_size=args.batch_size, shuffle=False, collate_fn=collator
    )
    validation_metrics, _ = evaluate_model(model, validation_loader, device)
    official_metrics, official_predictions = evaluate_model(model, official_loader, device)
    result = {
        "architecture": args.architecture,
        "model_name": args.model_name,
        "seed": int(os.environ.get("SEED", "42")),
        "max_length": args.max_length,
        "metric": "exact_span_micro_f1",
        "data": {
            "train": str(args.train),
            "internal_validation": str(args.validation),
            "official_development": str(args.official),
        },
        "internal_validation": validation_metrics,
        "official_development": official_metrics,
    }
    write_json(args.metrics, result)
    write_json(args.official_predictions, official_predictions)


def evaluate(args):
    device = get_device()
    model, metadata = load_checkpoint(args.checkpoint, device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    records = read_json(args.input)
    loader = DataLoader(
        SequenceNERDataset(records),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=BatchCollator(tokenizer, metadata["max_length"]),
    )
    metrics, predictions = evaluate_model(model, loader, device)
    write_json(args.metrics, {"architecture": metadata["architecture"], "official_development": metrics})
    write_json(args.predictions, predictions)


def main():
    parser = argparse.ArgumentParser(description="BERT-BIO 和 BERT-CRF NER 组件对比实验。")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    train_parser.add_argument("--model-name", default="bert")
    train_parser.add_argument("--train", required=True)
    train_parser.add_argument("--validation", required=True)
    train_parser.add_argument("--official", required=True)
    train_parser.add_argument("--checkpoint", required=True)
    train_parser.add_argument("--metrics", required=True)
    train_parser.add_argument("--official-predictions", required=True)
    train_parser.add_argument("--epochs", type=int, default=hp.epochs)
    train_parser.add_argument("--batch-size", type=int, default=hp.batch_size)
    train_parser.add_argument("--max-length", type=int, default=hp.max_length)
    train_parser.add_argument("--learning-rate", type=float, default=hp.lr)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--input", required=True)
    evaluate_parser.add_argument("--metrics", required=True)
    evaluate_parser.add_argument("--predictions", required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=hp.batch_size)
    args = parser.parse_args()
    train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
