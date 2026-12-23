"""根据保存的端到端pipeline输出追踪标准答案中的症状提及。"""

import argparse
import json
from collections import Counter
from pathlib import Path


SYMPTOM_BIO_START_LABELS = {"B", "B-Symptom"}
SYMPTOM_BIO_INSIDE_LABELS = {"I", "I-Symptom"}


def _key(dialogue_id, sentence_id):
    return str(dialogue_id), str(sentence_id)


def _spans_from_bio(bio_label):
    """从原始数据集的BIO标签中恢复字符区间。"""
    labels = str(bio_label or "").split()
    spans = []
    start = None
    for index, label in enumerate(labels + ["O"]):
        is_symptom_start = label in SYMPTOM_BIO_START_LABELS
        is_symptom_inside = label in SYMPTOM_BIO_INSIDE_LABELS
        if is_symptom_start:
            if start is not None:
                spans.append((start, index))
            start = index
        elif is_symptom_inside:
            continue
        else:
            if start is not None:
                spans.append((start, index))
                start = None
    return spans


def _mentions_for_turn(turn):
    indexed_spans = turn.get("symptom_idx")
    if indexed_spans is None:
        indexed_spans = _spans_from_bio(turn.get("BIO_label"))
    else:
        indexed_spans = [(int(span[0]), int(span[1])) for span in indexed_spans]

    norms = turn.get("symptom_norm", [])
    statuses = turn.get("symptom_type", [])
    if len(norms) != len(indexed_spans) or len(statuses) != len(indexed_spans):
        raise ValueError(
            "Symptom BIO spans, normalized terms, and status labels are misaligned "
            f"for dialogue {turn.get('id')} turn {turn.get('sentence_id')}"
        )
    return [
        {
            "span": span,
            "norm": norms[index] if index < len(norms) else None,
            "status": str(statuses[index]) if index < len(statuses) else None,
        }
        for index, span in enumerate(indexed_spans)
    ]


def analyze(predictions_path, labels_path):
    with open(predictions_path, "r", encoding="utf8") as handle:
        predictions = json.load(handle)
    with open(labels_path, "r", encoding="utf8") as handle:
        labels = json.load(handle)

    gold_by_turn = {}
    if isinstance(labels, list):
        for turn in labels:
            gold_by_turn[_key(turn.get("id"), turn.get("sentence_id"))] = _mentions_for_turn(turn)
    else:
        for dialogue_id, dialogue in labels.items():
            for turn in dialogue.get("dialogue", []):
                gold_by_turn[_key(dialogue_id, turn.get("sentence_id"))] = _mentions_for_turn(turn)

    counts = Counter()
    total_gold = 0
    total_predicted = 0
    for result in predictions:
        turn_key = _key(result.get("id"), result.get("sentence_id"))
        gold_mentions = gold_by_turn.get(turn_key, [])
        predicted_mentions = result.get("ner", [])
        predicted_norms = result.get("norm", [])
        predicted_statuses = result.get("clf", [])
        if len(predicted_norms) != len(predicted_mentions) or len(predicted_statuses) != len(predicted_mentions):
            mentions = result.get("mentions", [])
            spans = [(item["start_position"], item["end_position"]) for item in predicted_mentions]
            cached_spans = [(item["start_position"], item["end_position"]) for item in mentions]
            if cached_spans == spans:
                selected = [max(item.get("candidates", []), key=lambda candidate: candidate["norm_score"], default={})
                            for item in mentions]
                predicted_norms = [candidate.get("norm") for candidate in selected]
                predicted_statuses = [candidate.get("status") for candidate in selected]
        if len(predicted_norms) != len(predicted_mentions) or len(predicted_statuses) != len(predicted_mentions):
            raise ValueError(
                "Pipeline prediction arrays are misaligned "
                f"for dialogue {result.get('id')} turn {result.get('sentence_id')}"
            )
        predicted_spans = [
            (int(item["start_position"]), int(item["end_position"]) + 1)
            for item in predicted_mentions
        ]
        total_gold += len(gold_mentions)
        total_predicted += len(predicted_mentions)

        matched_predictions = set()
        for gold in gold_mentions:
            matching_indices = [
                index for index, span in enumerate(predicted_spans)
                if span == gold["span"] and index not in matched_predictions
            ]
            if not matching_indices:
                counts["ner_miss"] += 1
                continue

            index = matching_indices[0]
            matched_predictions.add(index)
            if predicted_norms[index] != gold["norm"]:
                counts["standardization_error"] += 1
            elif str(predicted_statuses[index]) != gold["status"]:
                counts["status_classification_error"] += 1
            else:
                counts["correct"] += 1

        counts["spurious_ner"] += len(predicted_spans) - len(matched_predictions)

    for key in ("ner_miss", "standardization_error", "status_classification_error", "correct", "spurious_ner"):
        counts.setdefault(key, 0)
    counts["total_gold_mentions"] = total_gold
    counts["total_predicted_mentions"] = total_predicted
    counts["gold_error_rate_denominator"] = total_gold
    counts["spurious_ner_rate_denominator"] = total_predicted
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析端到端 pipeline 的错误来源。")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze(args.predictions, args.labels)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
