"""在排序后的候选列表上评估已保存的症状标准化模型。"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from configs.model_config import NormRetrievalHparams as hp
from utils.device import get_device, to_device


def _rank_candidates(model, tokenizer, query, candidates, device):
    if not candidates:
        return []
    encoded = tokenizer(
        text=[query] * len(candidates),
        text_pair=candidates,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=hp.max_length,
    )
    logits = model(**to_device(encoded, device)).logits
    scores = logits[:, 1].detach().cpu().tolist()
    return [candidate for _, candidate in sorted(zip(scores, candidates), reverse=True)]


def evaluate(checkpoint, data_path, output_path=None):
    with open(data_path, "r", encoding="utf8") as handle:
        records = json.load(handle)

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    model = to_device(model, device)
    model.eval()

    recall_hits = 0
    reciprocal_rank = 0.0
    evaluated = 0
    ranked_records = []
    with torch.no_grad():
        for record in records:
            candidates = list(dict.fromkeys(record.get("normalized_result", [])))
            gold = record.get("label")
            ranked = _rank_candidates(model, tokenizer, record["text"], candidates, device)
            if gold in candidates[:20]:
                recall_hits += 1
            if gold in ranked[:20]:
                reciprocal_rank += 1.0 / (ranked.index(gold) + 1)
            evaluated += 1
            ranked_records.append({
                "id": record.get("id"),
                "text": record.get("text"),
                "label": gold,
                "candidates": candidates[:20],
                "ranked_candidates": ranked[:20],
                "gold_in_candidates": gold in candidates[:20],
            })

    metrics = {
        "recall_at_20": recall_hits / evaluated if evaluated else 0.0,
        "mrr_at_20": reciprocal_rank / evaluated if evaluated else 0.0,
        "n_queries": evaluated,
        "checkpoint": str(checkpoint),
        "data_path": str(data_path),
    }
    result = {"metrics": metrics, "records": ranked_records}
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估已保存的症状标准化模型。")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.output)
