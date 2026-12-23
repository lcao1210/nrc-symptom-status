"""在指定的JSON数据划分上评估已保存的三分类状态分类器。"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from configs.model_config import ClassificationHparams as hp
from models.classification.data_loader import DataListTrain
from utils.device import get_device, to_device


LABEL2IDX = {"0": 0, "1": 1, "2": 2}
STATUS_LABELS = [0, 1, 2]


def evaluate(checkpoint, data_path, output_path=None):
    with open(data_path, "r", encoding="utf8") as handle:
        data = json.load(handle)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=3)
    device = get_device()
    model = to_device(model, device)

    def collate(batch):
        contexts = [context for context, _ in batch]
        encoded = tokenizer(contexts, return_tensors="pt", truncation=True, padding="max_length", max_length=hp.max_length)
        labels = torch.tensor([LABEL2IDX[label] for _, label in batch])
        return encoded, labels

    loader = DataLoader(DataListTrain(data), batch_size=hp.batch_size, collate_fn=collate)
    gold, predicted = [], []
    model.eval()
    with torch.no_grad():
        for encoded, labels in loader:
            logits = model(**to_device(encoded, device)).logits
            gold.extend(labels.tolist())
            predicted.extend(torch.argmax(logits, dim=1).tolist())
    metrics = {
        "macro_f1": float(f1_score(gold, predicted, labels=STATUS_LABELS, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(gold, predicted, labels=STATUS_LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(gold, predicted, labels=STATUS_LABELS, average="macro", zero_division=0)),
        "per_class": classification_report(gold, predicted, labels=STATUS_LABELS, output_dict=True, zero_division=0),
        "n_examples": len(gold),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf8") as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估指定的症状状态分类 checkpoint。")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.output)
