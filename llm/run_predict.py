import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from configs.datasets import add_dataset_argument, get_dataset, mappings_path, official_path
from llm.predict import COT_STRATEGIES, STRATEGY_MAX_TOKENS, NonRetryableLLMError, predict_symptoms
from llm.protocol import (
    DIRECT_STRATEGIES, HARD_AGGREGATORS, STAGE_MAX_TOKENS, condition_protocol,
    freeze_manifest, json_sha256, snapshot_sources,
)


AVAILABLE_STRATEGIES = list(DIRECT_STRATEGIES)


def run_strategy(strategy, test_data, model, api_url, api_key, result_dir, temperature=0.2,
                 mapping_path=None, resume=False, dataset=None, regime="direct",
                 served_model_revision=None, inference_backend=None, retry_failed=False):
    if strategy not in DIRECT_STRATEGIES or regime not in {"direct", "staged"}:
        raise ValueError("Unknown LLM strategy or inference regime")
    if not api_url or not api_key or not model or temperature <= 0:
        raise ValueError("API URL, API key, model and a positive temperature are required")
    spec = get_dataset(dataset)
    mapping_path = str(mapping_path or mappings_path(spec))
    model_short = model.split("/")[-1]
    if not model_short or any(char in model_short for char in ("\\", ":")):
        raise ValueError("Model name cannot be used as a result filename")
    suffix = strategy if regime == "direct" else "staged_" + strategy
    result_root = Path(result_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    result_file = result_root / f"predictions_{model_short}_{suffix}.jsonl"
    trace_path = result_file.with_suffix(".requests.jsonl")
    protocol = condition_protocol(
        spec.dataset_id, strategy, regime, model, api_url, temperature, mapping_path,
        test_data, served_model_revision, inference_backend,
    )
    protocol_id = freeze_manifest(
        result_file.with_suffix(".manifest.json"), protocol, resume, result_file.exists(),
    )
    snapshot_sources(result_root, protocol["sources_sha256"])
    latest = {}
    if result_file.exists():
        with result_file.open(encoding="utf8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("protocol_sha256") != protocol_id:
                    raise ValueError("Prediction record does not match its frozen manifest")
                latest[str(record["case_id"])] = record
    completed = {case_id for case_id, record in latest.items()
                 if "error" not in record and "predictions" in record}
    max_retries = protocol["max_retries"]
    retry_delay = protocol["retry_delay_seconds"]
    if max_retries < 0 or retry_delay < 0:
        raise ValueError("Retry count and retry delay must be nonnegative")
    # Windows的路径长度上限为260个字符，因此检查点文件名只带哈希
    # 前缀；完整标识符保存在各文件内部并在使用时核验。
    checkpoint_dir = result_root / "stage_checkpoints" / protocol_id[:16]
    if regime == "staged":
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    progress = tqdm(test_data.items(), desc=f"[{spec.dataset_id}/{suffix}]",
                    total=len(test_data), unit="dialogue", dynamic_ncols=True, file=sys.stdout)
    failures = 0
    for raw_case_id, case_data in progress:
        case_id = str(raw_case_id)
        if case_id in completed or (case_id in latest and not retry_failed):
            continue
        stages = {}
        checkpoint = checkpoint_dir / (json_sha256(case_id)[:16] + ".json")
        if regime == "staged" and checkpoint.exists():
            cached = json.loads(checkpoint.read_text(encoding="utf8"))
            if cached.get("protocol_sha256") != protocol_id or cached.get("case_id") != case_id:
                raise ValueError("Stage checkpoint does not match the current case and protocol")
            stages.update(cached["stages"])

        def save_stages(value):
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "case_id": case_id, "protocol_sha256": protocol_id, "stages": value,
            }, ensure_ascii=False), encoding="utf8")
            temporary.replace(checkpoint)

        def trace(stage, record):
            value = {
                "case_id": case_id, "dataset": spec.dataset_id, "regime": regime,
                "strategy": strategy, "stage": stage, "protocol_sha256": protocol_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(), **record,
            }
            text = json.dumps(value, ensure_ascii=False).replace(api_key, "[redacted]")
            with trace_path.open("a", encoding="utf8") as handle:
                handle.write(text + "\n")

        output = {
            "case_id": case_id, "dataset": spec.dataset_id, "strategy": strategy,
            "prompt_variant": strategy, "regime": regime, "model": model,
            "temperature": temperature, "mapping_path": mapping_path,
            "protocol_sha256": protocol_id,
            "served_model_revision": served_model_revision, "inference_backend": inference_backend,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "max_tokens": STAGE_MAX_TOKENS if regime == "staged" else STRATEGY_MAX_TOKENS[strategy],
        }
        started = time.perf_counter()
        try:
            kwargs = dict(
                dialogue_data=case_data, api_url=api_url, api_key=api_key, model=model,
                strategy=strategy, max_retries=max_retries, retry_delay=retry_delay,
                temperature=temperature, mapping_path=mapping_path, dataset=spec.dataset_id, trace=trace,
            )
            if regime == "staged":
                from llm.staged import predict_staged
                from utils.metrics import aggregate_hard_mentions

                result = predict_staged(**kwargs, stage_cache=stages, stage_completed=save_stages,
                                        ner_chunk=protocol["staged_ner_chunk"],
                                        norm_chunk=protocol["staged_norm_chunk"])
                aggregations = {rule: aggregate_hard_mentions(result["mentions"], rule)
                                for rule in HARD_AGGREGATORS}
                output.update(result)
                output["aggregations"] = aggregations
                output["predictions"] = aggregations["latest_mention"]
            else:
                result = predict_symptoms(**kwargs)
                output.update(predictions=result.symptoms, audit=result.audit)
                if strategy in COT_STRATEGIES:
                    output["analysis"] = result.analysis
            output["elapsed_seconds"] = time.perf_counter() - started
        except Exception as exc:
            failures += 1
            progress.set_postfix(failed=failures)
            output.update(error=str(exc).replace(api_key, "[redacted]"),
                          elapsed_seconds=time.perf_counter() - started)
            if regime == "staged":
                output["stages"] = stages
                save_stages(stages)
            with result_file.open("a", encoding="utf8") as handle:
                handle.write(json.dumps(output, ensure_ascii=False) + "\n")
            if isinstance(exc, NonRetryableLLMError):
                raise
            continue
        with result_file.open("a", encoding="utf8") as handle:
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
    progress.close()
    return result_file


def main():
    parser = argparse.ArgumentParser(description="Run direct or staged LLM symptom-status inference")
    parser.add_argument("--strategy", choices=AVAILABLE_STRATEGIES + ["all"], default="few_shot")
    parser.add_argument("--strategies", default=None)
    parser.add_argument("--regime", choices=("direct", "staged"), default="direct")
    parser.add_argument("--result-dir", default="results")
    parser.add_argument("--test-path", default=None)
    parser.add_argument("--mapping-path", default=None)
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-32B-Instruct"))
    parser.add_argument("--api-url", default=os.environ.get("LLM_API_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--served-model-revision", default=os.environ.get("LLM_SERVED_MODEL_REVISION"))
    parser.add_argument("--inference-backend", default=os.environ.get("LLM_INFERENCE_BACKEND"))
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    add_dataset_argument(parser)
    args = parser.parse_args()
    if not args.api_url or not args.api_key:
        parser.error("--api-url and --api-key (or their environment variables) are required")
    spec = get_dataset(args.dataset)
    data = json.loads(Path(args.test_path or official_path(spec)).read_text(encoding="utf8"))
    strategies = ([item.strip() for item in args.strategies.split(",")] if args.strategies else
                  AVAILABLE_STRATEGIES if args.strategy == "all" else [args.strategy])
    for strategy in strategies:
        path = run_strategy(
            strategy, data, args.model, args.api_url, args.api_key, args.result_dir,
            args.temperature, args.mapping_path, args.resume, spec.dataset_id, args.regime,
            args.served_model_revision, args.inference_backend, retry_failed=args.retry_failed,
        )
        print(path)


if __name__ == "__main__":
    main()
