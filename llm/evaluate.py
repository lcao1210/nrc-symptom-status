import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(file_path):
    with open(file_path, encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_symptom_mapping(mapping_path):
    return json.loads(Path(mapping_path).read_text(encoding="utf8"))[0]


def latest_prediction_records(records):
    latest = {}
    for record in records:
        if record.get("case_id") is not None:
            latest[str(record["case_id"])] = record
    return list(latest.values())


def convert_predictions_to_dict(predictions, aggregation=None):
    from utils.metrics import aggregate_hard_mentions

    result = {}
    for record in predictions:
        case_id = record.get("case_id")
        if case_id is None:
            continue
        if "error" in record:
            result[str(case_id)] = {}
            continue
        if aggregation is not None:
            if record.get("regime") != "staged" or "mentions" not in record:
                raise ValueError("Hard aggregation requires staged mention predictions")
            symptoms = aggregate_hard_mentions(record["mentions"], aggregation)
        else:
            symptoms = record.get("predictions") or {}
        result[str(case_id)] = {symptom: str(int(status)) if isinstance(status, bool) else str(status)
                                for symptom, status in symptoms.items()}
        if any(status not in {"0", "1", "2"} for status in result[str(case_id)].values()):
            raise ValueError("Prediction contains an invalid status")
    return result


def analyze_errors(pred_dict, labels):
    errors = defaultdict(int)
    for case_id, gold in labels.items():
        predicted = pred_dict.get(case_id, {})
        for symptom, status in gold.items():
            found = predicted.get(symptom)
            if found is None:
                errors["missed"] += 1
            elif found == str(status):
                errors["correct"] += 1
            else:
                errors[f"status_{status}_to_{found}"] += 1
        errors["hallucination"] += sum(symptom not in gold for symptom in predicted)
    errors["total_labeled"] = sum(len(value) for value in labels.values())
    errors["predicted_symptoms"] = sum(len(value) for value in pred_dict.values())
    errors["status_mismatches"] = sum(count for name, count in errors.items()
                                     if name.startswith("status_") and "_to_" in name)
    return dict(errors)


def _status_metrics(predictions, labels):
    result = {}
    for status in ("0", "1", "2"):
        tp = fp = fn = 0
        for case_id, gold in labels.items():
            gold_set = {name for name, value in gold.items() if str(value) == status}
            pred_set = {name for name, value in predictions.get(case_id, {}).items() if value == status}
            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
        result[status] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "tp": tp, "fp": fp, "fn": fn,
        }
    return result


def _gold_spans(turn):
    tags = turn.get("BIO_label", "").split()
    if len(tags) != len(turn["sentence"]):
        return None
    spans, start = [], None
    for index, tag in enumerate(tags + ["O"]):
        is_symptom = tag.endswith("Symptom")
        if start is not None and (not is_symptom or tag.startswith("B")):
            spans.append((start, index))
            start = None
        if is_symptom and start is None:
            start = index
    return spans


def evaluate_stages(records, raw_labels, mapping):
    from utils.metrics import evaluate_local

    latest = {str(record["case_id"]): record for record in records}
    local_records, local_gold = [], []
    counts = defaultdict(int)
    for case_id, case in raw_labels.items():
        record = latest.get(str(case_id), {})
        stages = record.get("stages", {})
        extracted = stages.get("extraction", {}).get("items", [])
        normalized = {item["mention_id"]: item["symptom"]
                      for item in stages.get("normalization", {}).get("items", [])}
        statuses = {item["mention_id"]: item["status"]
                    for item in stages.get("status", {}).get("items", [])}
        mentions = record.get("mentions", []) if "error" not in record else []
        for turn_index, turn in enumerate(case["dialogue"]):
            predicted = [item for item in mentions if item["turn_index"] == turn_index]
            local_records.append({"norm": [item["symptom"] for item in predicted],
                                  "clf": [int(item["status"]) for item in predicted]})
            local_gold.append(turn)
            spans = _gold_spans(turn)
            norms, labels = turn.get("symptom_norm", []), turn.get("symptom_type", [])
            if spans is None or len(spans) != len(norms) or len(norms) != len(labels):
                counts["unaligned_gold_turns"] += 1
                continue
            candidates = [item for item in extracted if item["turn_index"] == turn_index]
            span_set = set(spans)
            counts["spurious_spans"] += sum((item["start"], item["end"]) not in span_set for item in candidates)
            counts["aligned_gold_mentions"] += len(spans)
            for (start, end), norm, status in zip(spans, norms, labels):
                matches = [item for item in candidates if (item["start"], item["end"]) == (start, end)]
                if not matches:
                    counts["extraction_miss"] += 1
                    continue
                matches = [item for item in matches if normalized.get(item["mention_id"]) == norm]
                if not matches:
                    counts["normalization_error"] += 1
                elif any(statuses.get(item["mention_id"]) == str(status) for item in matches):
                    counts["correct"] += 1
                else:
                    counts["status_error"] += 1
    precision, recall, f1 = evaluate_local(local_records, local_gold, mapping)
    return {
        "symptom_status": {"precision": precision, "recall": recall, "f1": f1},
        "n_turns": len(local_gold),
        "nonempty_gold_turns": sum(bool(turn.get("symptom_norm")) for turn in local_gold),
        "first_failure": dict(counts),
    }


def request_statistics(trace_path):
    stats = {"api_requests": 0, "request_seconds": 0.0, "prompt_tokens": 0,
             "completion_tokens": 0, "total_tokens": 0, "usage_missing_requests": 0,
             "truncated_responses": 0}
    models, fingerprints = set(), set()
    if not trace_path or not Path(trace_path).exists():
        return dict(stats, trace_available=False)
    with Path(trace_path).open(encoding="utf8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            stats["api_requests"] += 1
            stats["request_seconds"] += record.get("elapsed_seconds", 0.0)
            response = record.get("response")
            if not isinstance(response, dict):
                stats["usage_missing_requests"] += 1
                continue
            usage = response.get("usage")
            if not isinstance(usage, dict):
                stats["usage_missing_requests"] += 1
            else:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    stats[key] += int(usage.get(key) or 0)
            if response.get("model"):
                models.add(response["model"])
            if response.get("system_fingerprint"):
                fingerprints.add(response["system_fingerprint"])
            stats["truncated_responses"] += sum(choice.get("finish_reason") == "length"
                                                for choice in response.get("choices", []))
    return dict(stats, trace_available=True, response_models=sorted(models),
                system_fingerprints=sorted(fingerprints))


def evaluate_file(result_path, labels_path, mapping_path, metadata=None, skip_empty_gold=True,
                  aggregation=None, trace_path=None):
    from utils.metrics import _set_scores, evaluate_global

    raw_predictions = load_jsonl(result_path)
    records = latest_prediction_records(raw_predictions)
    raw_labels = json.loads(Path(labels_path).read_text(encoding="utf8"))
    labels = {str(key): case.get("implicit_info", {}).get("Symptom", {}) for key, case in raw_labels.items()}
    mapping = load_symptom_mapping(mapping_path)
    expected = set(labels)
    successful = {str(record["case_id"]) for record in records
                  if "error" not in record and "predictions" in record}
    observed = {str(record["case_id"]) for record in records}
    case_counts = defaultdict(int)
    for record in raw_predictions:
        case_counts[str(record["case_id"])] += 1
    appended = sum(count - 1 for count in case_counts.values())
    internal = sum(int(record.get("audit", {}).get("retry_count", 0)) for record in records)
    pred_dict = convert_predictions_to_dict(records, aggregation)
    pred_dict = {key: {name: value for name, value in symptoms.items() if name in mapping}
                 for key, symptoms in pred_dict.items()}
    global_metrics = evaluate_global(
        pred_dict, {key: {"implicit_info": {"Symptom": value}} for key, value in labels.items()},
        mapping, skip_empty_gold=skip_empty_gold,
    )
    global_metrics["status_class_metrics"] = _status_metrics(pred_dict, labels)
    per_dialogue = []
    for case_id, gold in labels.items():
        if skip_empty_gold and not gold:
            continue
        predicted = pred_dict.get(case_id, {})
        per_dialogue.append({
            "case_id": case_id,
            "gssi_f1": _set_scores(set(predicted.items()), {(name, str(value)) for name, value in gold.items()})[2],
            "gsi_f1": _set_scores(set(predicted), set(gold))[2],
        })
    failed = sum("error" in record for record in records)
    metrics = {
        "global": global_metrics, "per_dialogue": per_dialogue,
        "error_analysis": analyze_errors(pred_dict, labels),
        "prediction_records": len(records), "raw_prediction_records": len(raw_predictions),
        "failed_records": failed, "expected_prediction_records": len(expected),
        "successful_prediction_records": len(successful & expected),
        "missing_prediction_records": len(expected - successful),
        "unexpected_prediction_records": len(observed - expected),
        "retry_records": appended + internal,
        "appended_retry_records": appended, "internal_retry_records": internal,
        "coverage_complete": not failed and not (expected - successful) and not (observed - expected),
        "failure_policy": "empty predictions on every failed or missing dialogue; retain the gold denominator",
        "result_path": str(result_path), "labels_path": str(labels_path), "mapping_path": str(mapping_path),
        "aggregation": aggregation,
        "request_statistics": request_statistics(trace_path),
    }
    if aggregation is not None or any(record.get("regime") == "staged" for record in records):
        metrics["local"] = evaluate_stages(records, raw_labels, mapping)
    if metadata:
        metrics.update(metadata)
    return metrics


def paired_bootstrap(rows_a, rows_b, repetitions=10000, seed=42):
    import numpy as np

    if [row["case_id"] for row in rows_a] != [row["case_id"] for row in rows_b]:
        raise ValueError("Paired bootstrap requires the same ordered dialogue IDs")
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    if not rows_a:
        return {"unit": "dialogue", "n_dialogues": 0, "comparisons": {}}
    keys = ("gssi_f1", "gsi_f1")
    differences = np.array([[a[key] - b[key] for key in keys] for a, b in zip(rows_a, rows_b)])
    rng = np.random.default_rng(seed)
    samples = np.empty((repetitions, len(keys)))
    for start in range(0, repetitions, 128):
        end = min(start + 128, repetitions)
        indices = rng.integers(0, len(rows_a), size=(end - start, len(rows_a)))
        samples[start:end] = differences[indices].mean(axis=1)
    result = {}
    for index, key in enumerate(keys):
        values = samples[:, index]
        result[key] = {
            "delta": float(differences[:, index].mean()),
            "ci95": [float(value) for value in np.percentile(values, [2.5, 97.5])],
            "p_value": float(min(1.0, 2 * min((values <= 0).mean(), (values >= 0).mean()))),
        }
    return {"unit": "dialogue", "n_dialogues": len(rows_a), "repetitions": repetitions,
            "seed": seed, "comparisons": result}


def main():
    from configs.datasets import add_dataset_argument, get_dataset, mappings_path, official_path
    from llm.protocol import HARD_AGGREGATORS

    parser = argparse.ArgumentParser(description="Evaluate direct or staged LLM predictions")
    parser.add_argument("results", nargs="*")
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--mapping", default=None)
    parser.add_argument("--aggregation", choices=HARD_AGGREGATORS, default=None)
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument("--errors", action="store_true")
    add_dataset_argument(parser)
    args = parser.parse_args()
    spec = get_dataset(args.dataset)
    files = [Path(path) for path in args.results] if args.results else sorted(Path(args.result_dir or "results").glob("predictions_*.jsonl"))
    files = [path for path in files if not path.name.endswith(".requests.jsonl")]
    if not files:
        parser.error("No prediction files found")
    for path in files:
        metrics = evaluate_file(path, args.labels or official_path(spec), args.mapping or mappings_path(spec),
                                aggregation=args.aggregation, trace_path=path.with_suffix(".requests.jsonl"))
        print(path.name, json.dumps(metrics["global"], ensure_ascii=False))
        if args.errors:
            print(json.dumps(metrics["error_analysis"], ensure_ascii=False))
        if args.metrics_dir:
            output = Path(args.metrics_dir) / (path.stem + ".json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
