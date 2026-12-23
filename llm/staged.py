import json
import time

from configs.datasets import get_dataset, mappings_path
from llm.predict import COT_STRATEGIES, call_llm_api, load_standard_symptoms
from llm.prompts import get_stage_prompt
from llm.protocol import DIRECT_STRATEGIES, STAGE_MAX_TOKENS, staged_ner_chunk, staged_norm_chunk
from utils.context import STATUS_WINDOW_RADIUS, status_window


def _schema(values):
    return {"type": "object", "additionalProperties": False, "required": ["items"],
            "properties": {"items": values}}


def _rows(parsed):
    if not isinstance(parsed, dict) or set(parsed) != {"items"} or not isinstance(parsed["items"], list):
        raise ValueError("Stage output must contain only an items array")
    return parsed["items"]


def _positions(sentence, text):
    positions, start = [], sentence.find(text)
    while start >= 0:
        positions.append(start)
        start = sentence.find(text, start + 1)
    return positions


def validate_extraction(parsed, sentences):
    """把每个输出数组按行序落回与它同行的输入句子。"""
    rows = _rows(parsed)
    if len(rows) != len(sentences):
        raise ValueError("The items array must hold exactly one entry per input line ("
                         + str(len(sentences)) + " lines)")
    spans, duplicates, errors, recovered = {}, [], [], False
    for line, (sentence, row) in enumerate(zip(sentences, rows), start=1):
        text = sentence["sentence"]
        if isinstance(row, str):
            row = [] if not row.strip() else [row]
            recovered = True
        if not isinstance(row, list) or any(not isinstance(entity, str) or not entity.strip() for entity in row):
            errors.append({"line": line, "sentence": text, "value": row,
                           "reason": "each line must be an array of non-empty strings copied from that line"})
            continue
        for entity in row:
            if entity not in text:
                errors.append({"line": line, "sentence": text, "entity": entity,
                               "reason": "entity does not appear verbatim in that line; copy characters from "
                                         "this line alone, without adding words other lines only implied"})
                continue
            taken = spans.setdefault(sentence["sentence_id"], [])
            used = {(entry["start"], entry["end"]) for entry in taken}
            position = next((start for start in _positions(text, entity)
                             if (start, start + len(entity)) not in used), None)
            if position is None:
                duplicates.append({"line": line, "entity": entity})
                continue
            taken.append({"text": entity, "start": position, "end": position + len(entity)})
    if errors:
        raise ValueError("Extracted entity is not verbatim text from its own line: "
                         + json.dumps(errors, ensure_ascii=False))
    items = [
        dict(span, sentence_id=sentence["sentence_id"])
        for sentence in sentences
        for span in sorted(spans.get(sentence["sentence_id"], ()),
                           key=lambda entry: (entry["start"], entry["end"]))
    ]
    audit = {"duplicate_spans": duplicates}
    if recovered:
        audit["alignment_recovered"] = "one entity per line"
    return {"items": items}, audit


def validate_aligned(parsed, labels, field, allowed, nullable=False, key="mention_id"):
    """按行序读取状态码或标准名，并在本地按键挂接。"""
    values = _rows(parsed)
    if len(values) != len(labels):
        raise ValueError("The items array must hold exactly one value per input line ("
                         + str(len(labels)) + " lines)")
    items = []
    for line, (label, value) in enumerate(zip(labels, values), start=1):
        if value is None or (nullable and isinstance(value, str) and not value.strip()):
            if nullable:
                items.append({key: label, field: None})
                continue
            raise ValueError("Line " + str(line) + " must give a " + field + ", not an empty value")
        if not isinstance(value, str) or value not in allowed:
            raise ValueError("Line " + str(line) + " gives a " + field + " outside the allowed values: "
                             + json.dumps(value, ensure_ascii=False))
        items.append({key: label, field: value})
    return {"items": items}, {}


def _merged_extraction(chunks, sentences):
    """从缓存的句子分块重建整段对话的跨度与mention ID。"""
    turn_index = {item["sentence_id"]: position for position, item in enumerate(sentences)}
    items = [
        dict(item, turn_index=turn_index[item["sentence_id"]])
        for key in sorted(chunks, key=int)
        for item in chunks[key]["items"]
        if item["sentence_id"] in turn_index
    ]
    items.sort(key=lambda item: (item["turn_index"], item["start"], item["end"]))
    for position, item in enumerate(items):
        item["mention_id"] = f"m{position:04d}"
    return items


def predict_staged(dialogue_data, api_url, api_key, model, strategy="few_shot",
                   temperature=0.2, mapping_path=None, dataset=None, max_retries=2,
                   retry_delay=1.0, trace=None, stage_cache=None, stage_completed=None,
                   ner_chunk=None, norm_chunk=None):
    if strategy not in DIRECT_STRATEGIES:
        raise ValueError("Unknown staged prompt strategy: " + strategy)
    spec = get_dataset(dataset)
    symptoms = load_standard_symptoms(mapping_path or mappings_path(spec))
    turns = dialogue_data["dialogue"]
    sentences = [
        {"sentence_id": str(turn["sentence_id"]), "speaker": turn["speaker"], "sentence": turn["sentence"]}
        for turn in turns
    ]
    stages = stage_cache if stage_cache is not None else {}
    chunk = int(ner_chunk or staged_ner_chunk())
    if chunk < 1:
        raise ValueError("ner_chunk must be positive")
    nchunk = int(norm_chunk or staged_norm_chunk())
    if nchunk < 1:
        raise ValueError("norm_chunk must be positive")
    started = time.perf_counter()

    def request(stage, block, schema, validator):
        prompt = get_stage_prompt(stage, block, symptoms, strategy, spec.dataset_id)
        response = call_llm_api(
            api_url, api_key, prompt, model, max_retries=max_retries,
            retry_delay=retry_delay, temperature=temperature,
            max_tokens=STAGE_MAX_TOKENS[stage], response_schema=schema,
            output_validator=validator,
            require_analysis=strategy in COT_STRATEGIES,
            allow_reasoning_prefix=strategy in COT_STRATEGIES,
            require_think_tags=strategy in COT_STRATEGIES,
            trace=(lambda record: trace(stage, record)) if trace is not None else None,
        )
        response["audit"] = response.pop("_audit", {})
        return response

    def save():
        if stage_completed is not None:
            stage_completed(stages)

    extraction = stages.setdefault("extraction", {"chunks": {}, "items": []})
    chunks = extraction.setdefault("chunks", {})
    extraction.pop("audit", None)
    for start in range(0, len(sentences), chunk):
        key = str(start)
        if key in chunks:
            continue
        block_sentences = sentences[start:start + chunk]
        result = request("extraction", {"sentences": block_sentences},
                         _schema({"type": "array", "items": {"type": "array",
                                                             "items": {"type": "string", "minLength": 1}}}),
                         lambda parsed, lines=block_sentences: validate_extraction(parsed, lines))
        chunks[key] = {"items": result["items"], "audit": result["audit"]}
        extraction["items"] = _merged_extraction(chunks, sentences)
        save()
    if not sentences:
        extraction["items"] = []
        extraction["audit"] = {"skipped": "empty dialogue"}
    extracted = extraction["items"]
    extracted_ids = [item["mention_id"] for item in extracted]

    cached = stages.get("normalization") if isinstance(stages.get("normalization"), dict) else {}
    if not extracted:
        stages["normalization"] = {"mention_ids": [], "items": [], "batches": {},
                                   "audit": {"skipped": "no extracted mentions"}}
    else:
        # 规范化只取决于实体字符串本身，因此每个去重后的字符串只占一行
        # 提问，答案再广播回携带该字符串的所有提及。批次保持较小，因为
        # 数错一个槽位会使其后的所有取值整体错位。
        entities = list(dict.fromkeys(item["text"] for item in extracted))
        batches = {key: value for key, value in cached.get("batches", {}).items()
                   if isinstance(value, dict) and int(key) < len(entities)}
        mapping, used = {}, []
        for start in range(0, len(entities), nchunk):
            batch = entities[start:start + nchunk]
            key = str(start)
            slot = batches.get(key)
            if not (isinstance(slot, dict) and slot.get("entities") == batch):
                result = request("normalization", {"mentions": [{"entity": entity} for entity in batch]},
                                 _schema({"type": "array", "items": {"anyOf": [{"type": "string", "enum": symptoms},
                                                                               {"type": "null"}]}}),
                                 lambda parsed, lines=batch: validate_aligned(
                                     parsed, lines, "symptom", set(symptoms), True, key="entity"))
                batches[key] = {"entities": batch,
                                "mapping": {item["entity"]: item["symptom"] for item in result["items"]},
                                "audit": result["audit"]}
                stages["normalization"] = {"mention_ids": extracted_ids, "batches": batches}
                save()
            mapping.update(batches[key]["mapping"])
            used.append(key)
        stages["normalization"] = {
            "mention_ids": extracted_ids,
            "batches": {key: batches[key] for key in used},
            "items": [{"mention_id": item["mention_id"], "symptom": mapping[item["text"]]}
                      for item in extracted],
            "audit": {"distinct_entities": len(entities), "extracted_mentions": len(extracted),
                      "normalization_requests": len(used)},
        }
    normalized = stages["normalization"]["items"]
    save()

    norms = {item["mention_id"]: item["symptom"] for item in normalized}
    retained = [dict(item, symptom=norms[item["mention_id"]]) for item in extracted
                if norms[item["mention_id"]] is not None]
    by_turn = {}
    for mention in retained:
        by_turn.setdefault(mention["turn_index"], []).append(mention)

    status_stage = stages.setdefault("status", {"turns": {}, "items": []})
    status_stage.pop("audit", None)
    for turn_index in sorted(by_turn):
        key = str(turn_index)
        ids = [mention["mention_id"] for mention in by_turn[turn_index]]
        if status_stage["turns"].get(key, {}).get("mention_ids") == ids:
            continue
        window, target_position = status_window(sentences, turn_index, STATUS_WINDOW_RADIUS)
        status_stage["turns"][key] = request("status", {
            "window": window, "target_position": target_position,
            "mentions": [{"entity": mention["text"], "symptom": mention["symptom"]}
                         for mention in by_turn[turn_index]],
        }, _schema({"type": "array", "items": {"type": "string", "enum": ["0", "1", "2"]}}),
            lambda parsed, turn_ids=ids: validate_aligned(parsed, turn_ids, "status", {"0", "1", "2"}))
        status_stage["turns"][key]["mention_ids"] = ids
        status_stage["items"] = [
            item for cached_key in sorted(status_stage["turns"], key=int)
            for item in status_stage["turns"][cached_key]["items"]
        ]
        save()
    if not retained:
        status_stage["turns"] = {}
        status_stage["items"] = []
        status_stage["audit"] = {"skipped": "no normalized mentions"}
    statuses = {item["mention_id"]: item["status"] for item in status_stage["items"]}
    mentions = [dict(item, status=statuses[item["mention_id"]]) for item in retained]

    def retry_count():
        total = 0
        for stage in stages.values():
            if not isinstance(stage, dict):
                continue
            nodes = [stage, *stage.get("chunks", {}).values(), *stage.get("turns", {}).values(),
                     *stage.get("batches", {}).values()]
            for node in nodes:
                if isinstance(node, dict):
                    total += int(node.get("audit", {}).get("retry_count", 0) or 0)
        return total

    return {
        "mentions": mentions,
        "stages": stages,
        "audit": {
            "max_tokens": STAGE_MAX_TOKENS,
            "ner_chunk": chunk,
            "norm_chunk": nchunk,
            "elapsed_seconds": time.perf_counter() - started,
            "retry_count": retry_count(),
            "extraction_requests": len(chunks),
            "normalization_requests": len(stages.get("normalization", {}).get("batches", {})),
            "status_requests": len(status_stage["turns"]),
            "extracted_mentions": len(extracted),
            "normalized_mentions": len(retained),
            "unmapped_mentions": len(extracted) - len(retained),
        },
    }
