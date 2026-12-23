import argparse
import json
import os
from pathlib import Path

from configs.datasets import add_dataset_argument, get_dataset, mappings_path, official_path
from llm.evaluate import evaluate_file, paired_bootstrap
from llm.protocol import (
    DIRECT_STRATEGIES, HARD_AGGREGATORS, INPUT_POLICY, STAGE_MAX_TOKENS, freeze_manifest,
    prompt_fingerprint, sha256_file, source_fingerprints, staged_input_policy, staged_norm_chunk,
    staged_ner_chunk,
)
from llm.run_predict import run_strategy


DEFAULT_MODEL = "Qwen/Qwen2.5-32B-Instruct"
AVAILABLE_STRATEGIES = DIRECT_STRATEGIES
STRATEGY_LABELS = {
    "zero_shot": "zero-shot", "few_shot": "few-shot",
    "cot": "pure chain-of-thought", "cot_few_shot": "chain-of-thought + few-shot",
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def _condition_id(strategy, regime="direct", aggregation=None):
    return f"qwen_{strategy}" if regime == "direct" else f"qwen_staged_{strategy}_{aggregation}"


def run_benchmark(model, strategies, test_path, labels_path, mapping_path, result_dir,
                  api_url, api_key, temperature=0.2, served_model_revision=None,
                  inference_backend=None, resume=False, test_limit=None,
                  official_development_role="final evaluation only", dataset=None,
                  regimes=("direct",), staged_strategies=("few_shot",),
                  bootstrap_repetitions=10000):
    spec = get_dataset(dataset)
    strategies, staged_strategies, regimes = tuple(strategies), tuple(staged_strategies), tuple(regimes)
    for selected in (strategies, staged_strategies):
        if set(selected) - set(DIRECT_STRATEGIES) or len(set(selected)) != len(selected):
            raise ValueError("Invalid or duplicate prompt strategies")
    if not regimes or set(regimes) - {"direct", "staged"} or len(set(regimes)) != len(regimes):
        raise ValueError("Regimes must be a nonempty selection of direct and staged")
    if ("direct" in regimes and not strategies) or ("staged" in regimes and not staged_strategies):
        raise ValueError("Each selected regime requires at least one prompt strategy")
    if official_development_role not in {"final evaluation only", "debug subset only"}:
        raise ValueError("Unknown split role")
    if not api_url or not api_key or not model or temperature <= 0:
        raise ValueError("API URL, API key, model and positive temperature are required")
    if bootstrap_repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    root = Path(result_dir)
    root.mkdir(parents=True, exist_ok=True)
    test_data = _read_json(test_path)
    if test_limit is not None:
        if test_limit <= 0 or official_development_role != "debug subset only":
            raise ValueError("A limited run must be explicitly marked debug subset only")
        ids = list(test_data)[:test_limit]
        test_data = {key: test_data[key] for key in ids}
        labels = _read_json(labels_path)
        if any(key not in labels for key in ids):
            raise ValueError("Labels do not cover the selected dialogue IDs")
        labels_path = root / "debug_labels.json"
        _write_json(labels_path, {key: labels[key] for key in ids})
    sources = source_fingerprints()
    protocol = {
        "dataset": spec.dataset_id, "base_model": model, "strategies": list(strategies),
        "regimes": list(regimes), "staged_strategies": list(staged_strategies),
        "hard_aggregators": list(HARD_AGGREGATORS), "temperature": temperature,
        "served_model_revision": served_model_revision, "inference_backend": inference_backend,
        "n_test_dialogues": len(test_data), "test_limit": test_limit,
        "test_path": str(test_path), "labels_path": str(labels_path), "mapping_path": str(mapping_path),
        "prompt_source_sha256": sources["llm/prompts.py"],
        "prompt_contract_sha256": prompt_fingerprint(spec.dataset_id),
        "test_sha256": sha256_file(test_path), "labels_sha256": sha256_file(labels_path),
        "mapping_sha256": sha256_file(mapping_path), "sources_sha256": sources,
        "official_development_role": official_development_role,
        "official_source": spec.official_source,
        "max_retries": int(os.environ.get("LLM_MAX_RETRIES", "2")),
        "retry_delay_seconds": float(os.environ.get("LLM_RETRY_DELAY", "1.0")),
        "max_tokens_by_strategy": {"zero_shot": 1024, "few_shot": 1024, "cot": 2048, "cot_few_shot": 2048},
        "max_tokens_by_stage": STAGE_MAX_TOKENS,
        "input_policy": INPUT_POLICY,
        "staged_ner_chunk": staged_ner_chunk(),
        "staged_norm_chunk": staged_norm_chunk(),
        "stage_input_policy": staged_input_policy(staged_ner_chunk(), staged_norm_chunk()),
        "aggregation_policy": {"vote_unit": "extracted mention", "tie_break": "latest tied mention",
                               "within_turn_order": "start, end, mention_id", "probabilities": False, "threshold": None},
        "evaluation": "utils.metrics.evaluate_global", "bootstrap_unit": "dialogue",
        "bootstrap_repetitions": bootstrap_repetitions,
    }
    freeze_manifest(root / "benchmark.manifest.json", protocol, resume,
                    (root / "llm_summary.json").exists())
    conditions, condition_metrics = [], {}
    for regime in regimes:
        selected = strategies if regime == "direct" else staged_strategies
        for strategy in selected:
            prediction_path = run_strategy(
                strategy, test_data, model, api_url, api_key, root,
                temperature, mapping_path, resume, spec.dataset_id, regime,
                served_model_revision, inference_backend,
            )
            aggregators = HARD_AGGREGATORS if regime == "staged" else (None,)
            for aggregation in aggregators:
                condition_id = _condition_id(strategy, regime, aggregation)
                label = f"{model}, {STRATEGY_LABELS[strategy]}"
                if regime == "staged":
                    label += f", three stages + {aggregation}"
                metadata = {
                    "dataset": spec.dataset_id, "model": model,
                    "regime": "staged_llm" if regime == "staged" else "prompted_llm",
                    "condition_id": condition_id, "condition_label": label,
                    "prompt_strategy": strategy, "temperature": temperature,
                    "served_model_revision": served_model_revision, "inference_backend": inference_backend,
                }
                metrics = evaluate_file(
                    prediction_path, labels_path, mapping_path, metadata=metadata,
                    aggregation=aggregation, trace_path=prediction_path.with_suffix(".requests.jsonl"),
                )
                metrics_path = root / f"metrics_{condition_id}.json"
                _write_json(metrics_path, metrics)
                condition_metrics[condition_id] = metrics
                errors = metrics["error_analysis"]
                gssi, gsi = metrics["global"]["symptom_status"], metrics["global"]["symptom_only"]
                record = {
                    **metadata, "aggregation": aggregation,
                    "prediction_path": str(prediction_path), "prediction_sha256": sha256_file(prediction_path),
                    "metrics_path": str(metrics_path),
                    "gssi": gssi["f1"], "gsi": gsi["f1"],
                    "gssi_precision": gssi["precision"], "gssi_recall": gssi["recall"],
                    "gsi_precision": gsi["precision"], "gsi_recall": gsi["recall"],
                    "lssi": metrics.get("local", {}).get("symptom_status", {}).get("f1"),
                    "lssi_precision": metrics.get("local", {}).get("symptom_status", {}).get("precision"),
                    "lssi_recall": metrics.get("local", {}).get("symptom_status", {}).get("recall"),
                    "local_first_failure": metrics.get("local", {}).get("first_failure"),
                    "status_class_metrics": metrics["global"]["status_class_metrics"],
                    "request_statistics": metrics["request_statistics"],
                    "shared_inference": regime == "staged",
                    "error_analysis": {
                        "correct_pairs": errors.get("correct", 0), "missed_gold": errors.get("missed", 0),
                        "status_mismatches": errors.get("status_mismatches", 0),
                        "spurious_predictions": errors.get("hallucination", 0),
                        "total_labeled": errors["total_labeled"],
                    },
                }
                for key in (
                    "failed_records", "expected_prediction_records", "successful_prediction_records",
                    "missing_prediction_records", "unexpected_prediction_records", "retry_records",
                    "internal_retry_records", "appended_retry_records", "coverage_complete",
                ):
                    record[key] = metrics[key]
                conditions.append(record)
    comparisons = []
    for strategy in staged_strategies:
        direct_id = _condition_id(strategy)
        if direct_id not in condition_metrics:
            continue
        for aggregation in HARD_AGGREGATORS:
            staged_id = _condition_id(strategy, "staged", aggregation)
            if staged_id in condition_metrics:
                result = paired_bootstrap(condition_metrics[staged_id]["per_dialogue"],
                                          condition_metrics[direct_id]["per_dialogue"], bootstrap_repetitions)
                comparisons.append({"condition_a": staged_id, "condition_b": direct_id, **result})
    if source_fingerprints() != sources:
        raise ValueError("Source code changed during inference; results cannot be published under this protocol")
    summary = {"schema_version": "llm-conditions-v6", "experiment": "llm_direct_and_staged",
               "base_model": model, "conditions": conditions, "protocol": protocol,
               "paired_comparisons": comparisons}
    path = root / "llm_summary.json"
    _write_json(path, summary)
    return path


def main():
    parser = argparse.ArgumentParser(description="Evaluate frozen direct and staged LLM conditions")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    parser.add_argument("--strategies", default=",".join(DIRECT_STRATEGIES))
    parser.add_argument("--regimes", default="direct")
    parser.add_argument("--staged-strategies", default="few_shot")
    parser.add_argument("--test-path", default=None)
    parser.add_argument("--labels-path", default=None)
    parser.add_argument("--mapping-path", default=None)
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--api-url", default=os.environ.get("LLM_API_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--served-model-revision", default=os.environ.get("LLM_SERVED_MODEL_REVISION"))
    parser.add_argument("--inference-backend", default=os.environ.get("LLM_INFERENCE_BACKEND"))
    parser.add_argument("--official-development-role", default="final evaluation only",
                        choices=("final evaluation only", "debug subset only"))
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    add_dataset_argument(parser)
    args = parser.parse_args()
    spec = get_dataset(args.dataset)
    result = run_benchmark(
        args.model, tuple(args.strategies.split(",")), args.test_path or official_path(spec),
        args.labels_path or args.test_path or official_path(spec), args.mapping_path or mappings_path(spec),
        args.result_dir or str(Path(spec.run_dir) / "llm"), args.api_url, args.api_key,
        args.temperature, args.served_model_revision, args.inference_backend, args.resume,
        args.test_limit, args.official_development_role, spec.dataset_id,
        tuple(args.regimes.split(",")), tuple(args.staged_strategies.split(",")), args.bootstrap_repetitions,
    )
    print(result)


if __name__ == "__main__":
    main()
