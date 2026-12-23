import hashlib
import json
import os
from pathlib import Path

from configs.datasets import get_dataset, mappings_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIRECT_STRATEGIES = ("zero_shot", "few_shot", "cot", "cot_few_shot")
HARD_AGGREGATORS = ("latest_mention", "majority_vote")
STAGE_MAX_TOKENS = {"extraction": 2048, "normalization": 2048, "status": 1024}
DEFAULT_STAGED_NER_CHUNK = 5
DEFAULT_STAGED_NORM_CHUNK = 12
INPUT_POLICY = {
    "scope": "full_dialogue",
    "fields": ["speaker", "sentence", "sentence_id"],
    "includes_self_report": False,
    "includes_diagnosis": False,
    "includes_gold_annotations": False,
    "truncation": "none; context-limit errors are recorded as failures",
    "uses_future_turns": True,
    "supervised_reference": "centred seven-slot window with a 254-character budget",
}
STAGED_FIELDS = {
    "extraction": "one raw sentence per input line, no identifiers",
    "normalization": "one distinct extracted entity string per input line, sent in batches",
    "status": "speaker-prefixed window lines with >> on the target line, then one entity|standard-term line",
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf8")).hexdigest()


def _staged_chunk(variable, default):
    raw = os.environ.get(variable, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(variable + " must be an integer") from exc
    if value < 1:
        raise ValueError(variable + " must be positive")
    return value


def staged_ner_chunk():
    """一次抽取请求打包的句子数；输出仍按行序对齐。"""
    return _staged_chunk("LLM_STAGED_NER_CHUNK", DEFAULT_STAGED_NER_CHUNK)


def staged_norm_chunk():
    """一次规范化请求打包的去重实体字符串数。"""
    return _staged_chunk("LLM_STAGED_NORM_CHUNK", DEFAULT_STAGED_NORM_CHUNK)


def staged_input_policy(chunk, norm_chunk):
    from utils.context import STATUS_WINDOW_RADIUS

    return {
        "scope": "stage_specific",
        "extraction_scope": f"up to {chunk} consecutive sentences of one dialogue, judged line by line",
        "normalization_scope": f"up to {norm_chunk} distinct extracted entity strings per request, each answer "
        "broadcast to every mention carrying that string, with the complete standard vocabulary listed once",
        "status_scope": f"target turn with up to {STATUS_WINDOW_RADIUS} turns on each side",
        "output_alignment": "stage answers are positional arrays; the model echoes no identifiers; "
        "mention identifiers are rebuilt from line order",
        "fields": STAGED_FIELDS,
        "includes_self_report": False,
        "includes_diagnosis": False,
        "includes_gold_annotations": False,
        "truncation": "none; context-limit errors are recorded as failures",
        "uses_future_turns": True,
        "supervised_reference": "the supervised pipeline uses the same centred window with a 254-character budget",
    }


def input_dialogues(data):
    return {
        str(case_id): {"dialogue": [
            {key: turn[key] for key in INPUT_POLICY["fields"] if key in turn}
            for turn in case["dialogue"]
        ]}
        for case_id, case in data.items()
    }


def prompt_fingerprint(dataset, strategies=DIRECT_STRATEGIES):
    from llm.predict import load_standard_symptoms
    from llm.prompts import get_prompt

    symptoms = load_standard_symptoms(mappings_path(get_dataset(dataset)))
    prompts = {
        strategy: get_prompt(strategy, "患者：当前对话占位文本。", symptoms, dataset=dataset)
        for strategy in strategies
    }
    return json_sha256(prompts)


def source_fingerprints():
    names = (
        "llm/prompts.py", "llm/prompt_examples.py", "llm/predict.py", "llm/models.py", "llm/staged.py",
        "llm/protocol.py", "llm/run_predict.py", "llm/evaluate.py",
        "utils/metrics.py", "utils/context.py", "experiments/llm_benchmark.py",
    )
    return {name: sha256_file(PROJECT_ROOT / name) for name in names}


def snapshot_sources(result_dir, sources):
    root = Path(result_dir) / "source_snapshot" / json_sha256(sources)
    for name, expected_hash in sources.items():
        content = (PROJECT_ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError("Source changed after the protocol was frozen: " + name)
        target = root / name
        if target.exists():
            if sha256_file(target) != expected_hash:
                raise ValueError("Source snapshot does not match its fingerprint: " + str(target))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return str(root)


def condition_protocol(dataset, strategy, regime, model, api_url, temperature,
                       mapping_path, data, served_model_revision=None, inference_backend=None):
    from llm.predict import STRATEGY_MAX_TOKENS

    response_format = os.environ.get("LLM_RESPONSE_FORMAT", "json_schema")
    if strategy in {"cot", "cot_few_shot"}:
        response_format = "none"
    chunk = staged_ner_chunk() if regime == "staged" else None
    norm_chunk = staged_norm_chunk() if regime == "staged" else None
    return {
        "schema_version": "llm-condition-v1",
        "dataset": get_dataset(dataset).dataset_id,
        "strategy": strategy,
        "regime": regime,
        "model": model,
        "served_model_revision": served_model_revision,
        "inference_backend": inference_backend,
        "endpoint_sha256": hashlib.sha256(api_url.encode("utf8")).hexdigest(),
        "temperature": temperature,
        "max_tokens": STAGE_MAX_TOKENS if regime == "staged" else STRATEGY_MAX_TOKENS[strategy],
        "max_retries": int(os.environ.get("LLM_MAX_RETRIES", "2")),
        "retry_delay_seconds": float(os.environ.get("LLM_RETRY_DELAY", "1.0")),
        "response_format": response_format.lower(),
        "resume_policy": "skip recorded dialogues unless retry_failed is explicitly requested",
        "extraction_locator": (
            "one output slot per input line; entity copied verbatim from that line; sentence and "
            "mention identifiers are rebuilt locally from line order"
            if regime == "staged" else None
        ),
        "validation_retry": "append prior response and local format/span errors; no gold labels" if regime == "staged" else None,
        "staged_ner_chunk": chunk,
        "staged_norm_chunk": norm_chunk,
        "mapping_sha256": sha256_file(mapping_path),
        "input_sha256": json_sha256(input_dialogues(data)),
        "input_policy": staged_input_policy(chunk, norm_chunk) if regime == "staged" else INPUT_POLICY,
        "sources_sha256": source_fingerprints(),
        "aggregation": {
            "rules": list(HARD_AGGREGATORS),
            "vote_unit": "extracted mention",
            "tie_break": "latest mention among tied statuses; within a turn use textual position",
            "probabilities": False,
            "threshold": None,
        } if regime == "staged" else None,
    }


def freeze_manifest(path, protocol, resume=False, predictions_exist=False):
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf8"))
        if previous != protocol:
            raise ValueError("Run protocol changed; use a new result directory: " + str(path))
        if not resume:
            raise FileExistsError("Run already exists; use --resume or a new result directory: " + str(path))
    else:
        if predictions_exist:
            raise ValueError("Existing predictions have no frozen manifest; use a new result directory")
        with path.open("x", encoding="utf8") as handle:
            json.dump(protocol, handle, ensure_ascii=False, indent=2)
    return json_sha256(protocol)
