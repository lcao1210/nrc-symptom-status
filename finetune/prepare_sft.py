"""构建对话级SFT记录，用于微调Qwen2.5-3B作对比。

用法（在仓库根目录）：
    python finetune/prepare_sft.py --dataset imcs-v2
    python finetune/prepare_sft.py --dataset cmdd

输出为finetune/data/<dataset>_sft/ 下的sharegpt风格JSONL，外加一份准备
摘要（各划分计数、sha256）。下面的prompt字符串与训练所用完全一致。
"""

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
VALIDATION_FRACTION = 0.15

# 句内同一症状多次出现时取优先级1>0>2，跨句后出现的句子覆盖前面的句子（CANE合并口径，仅CMDD用于一致性校验）。
STATUS_PRIORITY = {"1": 3, "0": 2, "2": 1}


def canonical_signature(record):
    turns = []
    for turn in record["dialogue"]:
        speaker = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(turn["speaker"]))).strip()
        sentence = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(turn["sentence"]))).strip()
        turns.append(f"{speaker}\t{sentence}")
    return "\n".join(turns)


def format_dialogue(record):
    return "\n".join(f"{turn['speaker']}：{turn['sentence']}" for turn in record["dialogue"]).strip()


def zero_shot_prompt(dialogue_text, symptoms, dataset_label):
    vocab = "、".join(symptoms)
    return f"""你是 {dataset_label} 医患对话的标准化症状状态标注助手。任务是对话级 symptom->status 标注（复现数据集标注口径），不是临床诊断。

标注规则：
1. 患者与医生的每句话都要检查；医生提问、回答、诊断、解释、建议及条件句中出现的标准化症状也可能是目标提及。
2. 只保留对话有直接文字或明确同义证据支持的概念；先把口语归一化为词表标准名（如“鼻涕”记为“鼻流涕”，“肚脐周围疼”记为“腹痛”，“气喘吁吁”记为“气喘”，“咳嗽有痰”记为“痰”），不得凭医学常识、药物名或疾病名自行增补对话未表达的概念。
3. 状态码只能取字符串 "0"/"1"/"2"：0=对话明确表达该概念不存在、否认或未发生；1=明确表达存在、发生、被确认或作为当前情况陈述；2=依据语料口径与上下文无法确定状态。
4. 结合整段对话判断否定、肯定、条件、可能性、提问及其回答；说话人身份、句式、否定词或诊断语境单独都不决定状态。同一症状的多次提及综合判断，对话级每个标准名最多输出一次。
5. 词表不是候选清单，不要逐项扫描补充“可能相关”的概念。近义词与疾病层级不可互推：“支气管炎”不推出“肺炎/气管炎/肺部感染”；“感染”不推出“病毒/细菌/呼吸道感染”；“积食”不等同于“消化不良”；“咳嗽”不推出“痰”，“痰/咳痰”也不推出“咳嗽”；“大便干燥”不等于“便秘”；“稀便/腹泻/大便性状异常”“舌苔发白/舌苔厚黄”须各自有证据才输出。

输出要求：只输出一个合法 JSON，根对象只含 "items"；每项只含 "symptom"（必须是词表内标准名）与 "status"（"0"/"1"/"2"）；无可输出症状时返回 {{"items": []}}。不要输出 Markdown、解释、Schema 或任何其他字段。

完整标准化症状词表（共 {len(symptoms)} 个，只能从中选取标准名）：
{vocab}

===== 当前对话开始 =====
{dialogue_text}
===== 当前对话结束 =====
请依据上述对话，只输出符合结构的 JSON 对象。"""


def imcs_v2_target(record, symptoms):
    """IMCS-V2 gold：每个标准化症状最后出现的轮级提及。"""
    latest = {}
    allowed = set(symptoms)
    for turn_index, turn in enumerate(record["dialogue"]):
        norms = turn.get("symptom_norm") or []
        labels = turn.get("symptom_type") or []
        if len(norms) != len(labels):
            raise ValueError(f"Annotation lengths differ in {record.get('_id')}")
        for pos, (symptom, status) in enumerate(zip(norms, labels)):
            if symptom not in allowed:
                raise ValueError(f"Unknown symptom: {symptom}")
            latest[symptom] = (turn_index, pos, str(status))
    ordered = [{"symptom": symptom, "status": latest[symptom][2]} for symptom in symptoms if symptom in latest]
    return json.dumps({"items": ordered}, ensure_ascii=False, separators=(",", ":"))


def cmdd_gold_from_implicit(record, allowed):
    block = record.get("implicit_info") or {}
    entries = block.get("Symptom") or {}
    out = {}
    for symptom, status in entries.items():
        if symptom not in allowed:
            raise ValueError(f"Unknown gold symptom: {symptom}")
        out[symptom] = str(status)
    return out


def cmdd_gold_from_turns(record, allowed):
    latest = {}
    for turn in record["dialogue"]:
        norms = turn.get("symptom_norm") or []
        labels = turn.get("symptom_type") or []
        if len(norms) != len(labels):
            raise ValueError(f"Annotation lengths differ in {record.get('_id')}")
        sentence_level = {}
        for symptom, status in zip(norms, labels):
            status = str(status)
            if symptom not in allowed:
                raise ValueError(f"Unknown symptom: {symptom}")
            if symptom not in sentence_level or STATUS_PRIORITY[status] > STATUS_PRIORITY[sentence_level[symptom]]:
                sentence_level[symptom] = status
        latest.update(sentence_level)
    return latest


def ordered_items(gold, symptoms):
    return [{"symptom": symptom, "status": gold[symptom]} for symptom in symptoms if symptom in gold]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def build_imcs_v2(raw_dir, out_dir):
    train = read_json(raw_dir / "IMCS-V2_train.json")
    dev = read_json(raw_dir / "IMCS-V2_dev.json")
    symptoms = list(read_json(raw_dir / "mappings.json")[0].keys())
    dev_signatures = {canonical_signature(value) for value in dev.values()}
    train = {key: value for key, value in train.items() if canonical_signature(value) not in dev_signatures}
    ids = sorted(train)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(ids)
    n_val = max(1, round(len(ids) * VALIDATION_FRACTION))
    val_ids = set(ids[:n_val])
    splits = {
        "train": {k: v for k, v in train.items() if k not in val_ids},
        "validation": {k: v for k, v in train.items() if k in val_ids},
        "test": dev,
    }
    summary = {"dataset": "imcs-v2", "seed": SPLIT_SEED, "validation_fraction": VALIDATION_FRACTION,
               "deduplicated_train_count": len(train), "split_counts": {}, "files": {}}
    for split, records in splits.items():
        summary["split_counts"][split] = write_jsonl(out_dir, split, records,
            lambda record: imcs_v2_target(record, symptoms), symptoms, "IMCS-V2")
        summary["files"][split] = file_stat(out_dir / f"{split}.jsonl")
    return summary


def build_cmdd(raw_dir, out_dir):
    sources = {
        "train": raw_dir / "IMCS-CMDD_train.json",
        "validation": raw_dir / "IMCS-CMDD_dev.json",
        "test": raw_dir / "IMCS-CMDD_test.json",
    }
    symptoms = list(read_json(raw_dir / "mappings.json")[0].keys())
    allowed = set(symptoms)
    splits = {}
    for name, path in sources.items():
        records = read_json(path)
        for key, value in records.items():
            value["_id"] = key
        splits[name] = records
    eval_signatures = {}
    for name in ("validation", "test"):
        for key, value in splits[name].items():
            eval_signatures.setdefault(canonical_signature(value), set()).add(f"{name}:{key}")
    seen = set()
    train = {}
    duplicate_within_train = []
    leakage = []
    for key in splits["train"]:
        signature = canonical_signature(splits["train"][key])
        if signature in eval_signatures:
            leakage.append(f"{key}->{'/'.join(sorted(eval_signatures[signature]))}")
            continue
        if signature in seen:
            duplicate_within_train.append(key)
            continue
        seen.add(signature)
        train[key] = splits["train"][key]
    final = {"train": train, "validation": splits["validation"], "test": splits["test"]}

    def target(record):
        gold = cmdd_gold_from_implicit(record, allowed)
        return json.dumps({"items": ordered_items(gold, symptoms)}, ensure_ascii=False, separators=(",", ":"))

    summary = {
        "dataset": "cmdd",
        "source_files": {k: str(v) for k, v in sources.items()},
        "split_rule": "official CMDD train/dev/test used as-is; train drops exact-duplicate dialogues and dialogues whose signature also appears in dev/test",
        "vocabulary_size": len(symptoms),
        "train_counts": {"official": len(splits["train"]), "kept": len(train),
                         "dropped_duplicate_within_train": len(duplicate_within_train),
                         "dropped_leakage_against_eval": len(leakage)},
        "split_counts": {}, "files": {},
    }
    mismatch_total = 0
    for split, records in final.items():
        for record in records.values():
            if cmdd_gold_from_turns(record, allowed) != cmdd_gold_from_implicit(record, allowed):
                mismatch_total += 1
        summary["split_counts"][split] = write_jsonl(out_dir, split, records, target, symptoms, "IMCS-CMDD")
        summary["files"][split] = file_stat(out_dir / f"{split}.jsonl")
    summary["recomputed_vs_implicit_mismatch_dialogues"] = mismatch_total
    return summary


def write_jsonl(out_dir, split, records, build_output, symptoms, dataset_label):
    label_counts = Counter()
    with (out_dir / f"{split}.jsonl").open("w", encoding="utf8") as handle:
        for dialogue_id, record in records.items():
            record["_id"] = dialogue_id
            output = build_output(record)
            for item in json.loads(output)["items"]:
                label_counts[item["status"]] += 1
            obj = {
                "id": dialogue_id,
                "dialogue": [{"speaker": t["speaker"], "sentence": t["sentence"], "sentence_id": t.get("sentence_id")}
                             for t in record["dialogue"]],
                "conversations": [
                    {"from": "human", "value": zero_shot_prompt(format_dialogue(record), symptoms, dataset_label)},
                    {"from": "gpt", "value": output},
                ],
            }
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return {"dialogues": len(records), "status_labels": dict(label_counts)}


def file_stat(path):
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "bytes": Path(path).stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("imcs-v2", "cmdd"), required=True)
    parser.add_argument("--raw-dir", default=None, help="defaults to the dataset registry raw dir")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / "datasets" / ("raw" if args.dataset == "imcs-v2" else "raw_cmdd")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "finetune" / "data" / f"{args.dataset.replace('-', '_')}_sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_imcs_v2(raw_dir, out_dir) if args.dataset == "imcs-v2" else build_cmdd(raw_dir, out_dir)
    (out_dir / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
