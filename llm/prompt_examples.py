import json
from functools import lru_cache

from configs.datasets import get_dataset, official_path, train_path
from data.experiment import deduplicate_train_against_dev, split_dialogues
from utils.context import status_window


EXAMPLE_LOCATIONS = {
    "imcs-v2": (("10024473", 18), ("10019980", 4), ("10269642", 9), ("10139412", 5), ("10448612", 12)),
    "cmdd": (("10164597", 6), ("10086719", 31), ("10279052", 4), ("10216182", 19), ("10711293", 12)),
}


def _spans(turn):
    tags = turn["BIO_label"].split()
    if len(tags) != len(turn["sentence"]):
        raise ValueError("BIO labels do not align with example sentence")
    result, start = [], None
    for index, tag in enumerate(tags + ["O"]):
        active = tag.endswith("Symptom")
        if start is not None and (not active or tag.startswith("B")):
            result.append((start, index))
            start = None
        if active and start is None:
            start = index
    norms = turn.get("symptom_norm", [])
    statuses = turn.get("symptom_type", [])
    if len(result) != len(norms) or len(norms) != len(statuses):
        raise ValueError("BIO spans and normalized training labels are misaligned")
    return [
        {"text": turn["sentence"][start:end], "norm": norm, "status": str(status),
         "start": start, "end": end}
        for (start, end), norm, status in zip(result, norms, statuses)
    ]


@lru_cache(maxsize=3)
def prompt_examples(dataset):
    spec = get_dataset(dataset)
    with open(train_path(spec), encoding="utf8") as handle:
        train = json.load(handle)
    if spec.deduplicate:
        with open(official_path(spec), encoding="utf8") as handle:
            official = json.load(handle)
        train, _ = deduplicate_train_against_dev(train, official)
    if spec.carve_internal_val:
        train, _, _ = split_dialogues(train, 0.15, 42)
    examples = []
    for case_id, turn_number in EXAMPLE_LOCATIONS[spec.dataset_id]:
        if case_id not in train:
            raise ValueError(f"Prompt example {case_id} is not in the training split for {spec.dataset_id}")
        turn = train[case_id]["dialogue"][turn_number - 1]
        spans = _spans(turn)
        if not spans:
            raise ValueError(f"Prompt example {case_id}/{turn_number} has no annotated symptom")
        local = turn.get("local_implicit_info") or {}
        if any(span["norm"] not in local for span in spans):
            raise ValueError(f"Prompt example {case_id}/{turn_number} lacks local training status labels")
        window, target_position = status_window(train[case_id]["dialogue"], turn_number - 1)
        following = train[case_id]["dialogue"][turn_number] if turn_number < len(train[case_id]["dialogue"]) else None
        examples.append({
            "case_id": case_id, "turn_number": turn_number,
            "sentence_id": str(turn["sentence_id"]), "speaker": turn["speaker"],
            "sentence": turn["sentence"], "spans": spans, "local": local,
            "window": window, "target_position": target_position,
            "next_sentence": following["sentence"] if following is not None and not _spans(following) else None,
        })
    if len(examples) != 5:
        raise ValueError("Each dataset requires exactly five fixed training examples")
    return tuple(examples)


def format_direct_examples(dataset):
    sections = []
    for index, example in enumerate(prompt_examples(dataset), start=1):
        items = [{"symptom": symptom, "status": str(status)}
                 for symptom, status in example["local"].items()]
        sections.append(
            f"示例 {index}（训练集 {example['case_id']}，第 {example['turn_number']} 轮）：\n"
            f"{example['speaker']}：{example['sentence']}\n"
            f"标注：{json.dumps({'items': items}, ensure_ascii=False)}"
        )
    return "\n\n".join(sections)


def format_stage_examples(dataset, stage):
    from llm.prompts import stage_input_sections

    sections = []
    for index, example in enumerate(prompt_examples(dataset), start=1):
        spans = example["spans"]
        if stage == "extraction":
            sentences = [{"sentence": example["sentence"]}]
            rows = [[span["text"] for span in spans]]
            if example["next_sentence"] is not None:
                sentences.append({"sentence": example["next_sentence"]})
                rows.append([])
            block, gold = {"sentences": sentences}, rows
        elif stage == "normalization":
            terms = {span["text"]: span["norm"] for span in reversed(spans)}
            entities = list(dict.fromkeys(span["text"] for span in spans))
            block = {"mentions": [{"entity": entity} for entity in entities]}
            gold = [terms[entity] for entity in entities]
        elif stage == "status":
            block = {
                "window": example["window"], "target_position": example["target_position"],
                "mentions": [{"entity": span["text"], "symptom": span["norm"]} for span in spans],
            }
            gold = [span["status"] for span in spans]
        else:
            raise ValueError("Unknown prompt stage: " + stage)
        sections.append(
            f"示例 {index}（训练集 {example['case_id']}，第 {example['turn_number']} 轮）：\n"
            f"{stage_input_sections(stage, block)}\n"
            f"标注：{json.dumps({'items': gold}, ensure_ascii=False)}"
        )
    return "\n\n".join(sections)
