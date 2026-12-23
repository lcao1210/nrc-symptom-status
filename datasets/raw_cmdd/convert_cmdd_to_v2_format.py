"""把CMDD发布包转换为IMCS-V2文件格式。

原始数据以 ../CMDD.zip为准，解压出的CMDD文件夹不必保留。
输出与本脚本同目录的IMCS-CMDD_{train,dev,test}.json和mappings.json。

CMDD每个文件存一段对话，形如 {"data-split", "example-id",
"dialogue-content": [{speaker, sentence, label, normalized, type}]}；这里按
example-id作键，它在全部2,067个文件中唯一。

本脚本处理的格式差异：
  * label：CMDD的BIO标签无分隔符，V2按字符逐tag分开并写全类型，
    故 "OOB" 变成 "O O B-Symptom"。以I开头且前面没有B的span（CMDD有
    38句如此）改以B开头，因为pipeline中每个规范名都对应一个span。
  * label合并：CMDD也会把一个提及拆成连续多个标注段，B标签因此多于规范名
    数。把每个不间断标注段收拢成一个span后若数量吻合，段内B改为I。
    这修复了21个错位句中的12个。
  * 无法配对的句子：剩余9句仍对不上，或标注段没有规范名，或名字没有对应
    段。这些句子的BIO label、normalized和type列表清空，其提及从NER、
    状态和对话级gold中移除，但句子仍保留作上下文。它们分布在7段对话中，
    没有对话因此丢失。
  * type：CMDD状态编码为1=True、2=False、3=Uncertain（见其readme.md），
    V2为1=有、0=没有、2=不确定，故按1->1、2->0、3->2重映射。
  * local_implicit_info：由symptom_norm和symptom_type构造。同一句内重复
    的症状按状态优先级 '1' > '0' > '2' 取值，这是官方V2规范给出的规则，
    且能精确复现已发布V2数据中的该字段。
  * implicit_info：CMDD没有对话级标注，gold按CANE的合并规则推导
    （Hu et al., ACM TALLIP 21(5), doi:10.1145/3511602,第4.2节）：同一
    症状后出现的句子覆盖先前的状态。CANE对CMDD每句报告一个窗口（其
    52,952/16,935/17,118窗口数与发布版句数一致），故合并其窗口即按句序合并。
  * diagnosis、self_report、report、explicit_info和dialogue_act在CMDD中
    没有来源，留空即可；pipeline代码不读取它们。

无法转换的记录整段丢弃：3段对话含normalized与type列表长度不等的句子，
不存在名-状态配对。分别是train 10121032、train 10707308（其唯一名字 "2"
是被错标的span，也是CMDD自己readme未计入的第161个词表项）和
test 10245749。剩余词表160项，与CANE Table 1的"1类、160项"一致。
"""

import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(HERE, "..", "CMDD.zip")
ZIP_ROOT = "CMDD"
SPLITS = ["train", "dev", "test"]
TOP_LEVEL_ORDER = ["diagnosis", "self_report", "explicit_info", "dialogue", "report", "implicit_info"]
UTTERANCE_ORDER = [
    "sentence_id",
    "speaker",
    "sentence",
    "dialogue_act",
    "BIO_label",
    "symptom_norm",
    "symptom_type",
    "local_implicit_info",
]
STATUS_REMAP = {"1": "1", "2": "0", "3": "2"}
STATUS_PRIORITY = {"1": 0, "0": 1, "2": 2}
BIO_TAG = {"B": "B-Symptom", "I": "I-Symptom", "O": "O"}
FILE_NAME = re.compile(r"^(train|dev|test)_(\d+)\.json$")


def build_local_implicit_info(symptom_norm, symptom_type):
    local = {}
    for name, status in zip(symptom_norm, symptom_type):
        if name not in local or STATUS_PRIORITY[status] < STATUS_PRIORITY[local[name]]:
            local[name] = status
    return local


def merge_dialogue_gold(sentences):
    """CANE第4.2节：后出现的提及覆盖同一症状的状态。"""
    gold = {}
    for local in sentences:
        gold.update(local)
    return gold


def build_bio_label(label, mention_count):
    """展开BIO标签，并对齐到IMCS的span约定。

    CMDD有38句以没有前置B- 的I- 标签开头，且会把部分提及拆成连续的标注
    段。两个IMCS发布版都是每个规范名对应一个以B开头的span，故孤立的句首
    I改为B；仍不够时，把不间断段内部的B改为I。span数与名字数仍不一致的
    句子整句返回全O。
    """
    tags = []
    previous = None
    for char in label:
        tags.append("B" if char == "I" and previous not in ("B", "I") else char)
        previous = char
    if tags.count("B") == mention_count:
        return tags, "kept"

    merged = []
    inside_segment = False
    for char in tags:
        if char == "O":
            inside_segment = False
            merged.append(char)
            continue
        merged.append("I" if inside_segment else "B")
        inside_segment = True
    if merged.count("B") == mention_count:
        return merged, "merged"
    return ["O"] * len(tags), "degraded"


def convert_sentence(sentence, position, dialogue_id, tally):
    text = str(sentence["sentence"])
    label = str(sentence["label"])
    names = [str(name) for name in sentence.get("normalized", [])]
    raw_types = [str(status) for status in sentence.get("type", [])]
    if len(label) != len(text):
        raise ValueError(f"{dialogue_id} sentence {position}: label length {len(label)} != text length {len(text)}")
    if any(char not in BIO_TAG for char in label):
        raise ValueError(f"{dialogue_id} sentence {position}: unknown BIO character in {label!r}")
    if len(names) != len(raw_types):
        return None
    if any(not name for name in names):
        raise ValueError(f"{dialogue_id} sentence {position}: empty normalized name")
    symptom_type = []
    for status in raw_types:
        if status not in STATUS_REMAP:
            raise ValueError(f"{dialogue_id} sentence {position}: unknown type {status!r}")
        symptom_type.append(STATUS_REMAP[status])
    tags, alignment = build_bio_label(label, len(names))
    tally[alignment] += 1
    if alignment == "degraded":
        names, symptom_type = [], []
    utterance = {
        "sentence_id": str(position),
        "speaker": str(sentence["speaker"]),
        "sentence": text,
        "dialogue_act": "",
        "BIO_label": " ".join(BIO_TAG[char] for char in tags),
        "symptom_norm": names,
        "symptom_type": symptom_type,
    }
    utterance["local_implicit_info"] = build_local_implicit_info(names, symptom_type)
    return utterance


def convert_dialogue(record, split, name, tally):
    dialogue_id = str(record["example-id"])
    declared = str(record.get("data-split", split))
    if declared != split:
        raise ValueError(f"{name}: data-split {declared!r} does not match folder {split!r}")
    utterances = []
    counted = {"kept": 0, "merged": 0, "degraded": 0}
    for position, sentence in enumerate(record["dialogue-content"], start=1):
        converted = convert_sentence(sentence, position, dialogue_id, counted)
        if converted is None:
            return None, dialogue_id, f"{split}/{name}"
        utterances.append(converted)
    for key in tally:
        tally[key] += counted[key]
    dialogue = {
        "diagnosis": "",
        "self_report": "",
        "explicit_info": {"Symptom": []},
        "dialogue": [{key: item[key] for key in UTTERANCE_ORDER} for item in utterances],
        "report": [],
        "implicit_info": {"Symptom": merge_dialogue_gold(item["local_implicit_info"] for item in utterances)},
    }
    return {key: dialogue[key] for key in TOP_LEVEL_ORDER}, dialogue_id, None


def read_release():
    splits = {split: {} for split in SPLITS}
    dropped = []
    tally = {"kept": 0, "merged": 0, "degraded": 0}
    with zipfile.ZipFile(ZIP_PATH) as archive:
        entries = {}
        for member in archive.namelist():
            root, _, path = member.partition("/")
            split_folder, _, name = path.rpartition("/")
            if root != ZIP_ROOT or not FILE_NAME.match(name):
                continue
            matched = FILE_NAME.match(name)
            if matched.group(1) != split_folder:
                raise ValueError(f"{member}: file name does not match its folder")
            entries[(split_folder, int(matched.group(2)))] = member
        for split in SPLITS:
            indexes = sorted(index for entry_split, index in entries if entry_split == split)
            for index in indexes:
                record = json.loads(archive.read(entries[(split, index)]).decode("utf-8"))
                dialogue, dialogue_id, problem = convert_dialogue(record, split, f"{split}_{index}.json", tally)
                if dialogue is None:
                    dropped.append({"dialogue_id": dialogue_id, "source": problem})
                    continue
                if dialogue_id in splits[split]:
                    raise ValueError(f"{split}: repeated example-id {dialogue_id}")
                splits[split][dialogue_id] = dialogue
    return splits, dropped, tally


def write_alignment_report(splits, tally, path):
    """逐句核对BIO span数与规范名数，把残余不一致写进对齐报告。"""
    mismatches = []
    total = 0
    for split in SPLITS:
        for dialogue_id, dialogue in splits[split].items():
            for turn in dialogue["dialogue"]:
                total += 1
                spans = sum(1 for tag in turn["BIO_label"].split(" ") if tag == "B-Symptom")
                if spans != len(turn["symptom_norm"]):
                    mismatches.append({"split": split, "dialogue_id": dialogue_id,
                                       "sentence_id": turn["sentence_id"], "spans": spans,
                                       "names": len(turn["symptom_norm"])})
    payload = {"sentences": total, "span_alignment": tally, "residual_mismatches": mismatches}
    aligned = sum(tally.values())
    if aligned != total:
        raise ValueError(f"span alignment tally {aligned} != retained sentences {total}")
    write_json(payload, path, indent=2)
    return payload


def build_mappings(splits):
    vocab = []
    seen = set()
    for split in SPLITS:
        for dialogue in splits[split].values():
            for turn in dialogue["dialogue"]:
                for name in turn["symptom_norm"]:
                    if name not in seen:
                        seen.add(name)
                        vocab.append(name)
    symptom_to_id = {name: index for index, name in enumerate(vocab)}
    bio_to_id = {tag: index for index, tag in enumerate(["PAD", "O", "B-Symptom", "I-Symptom"])}
    status_to_id = {"0": 0, "1": 1, "2": 2}
    return [
        symptom_to_id,
        {index: name for name, index in symptom_to_id.items()},
        bio_to_id,
        {index: tag for tag, index in bio_to_id.items()},
        status_to_id,
        {index: status for status, index in status_to_id.items()},
    ]


def write_json(payload, path, indent=4):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)


def main():
    splits, dropped, tally = read_release()
    for split, records in splits.items():
        write_json(records, os.path.join(HERE, f"IMCS-CMDD_{split}.json"))
        utterances = sum(len(record["dialogue"]) for record in records.values())
        mentions = sum(len(turn["symptom_norm"]) for record in records.values() for turn in record["dialogue"])
        labelled = sum(bool(turn["symptom_norm"]) for record in records.values() for turn in record["dialogue"])
        print(f"IMCS-CMDD_{split}.json: {len(records)} dialogues, {utterances} utterances, "
              f"{mentions} mentions, {labelled} utterances with gold")
    mappings = build_mappings(splits)
    write_json(mappings, os.path.join(HERE, "mappings.json"), indent=None)
    report = write_alignment_report(splits, tally, os.path.join(HERE, "alignment_report.json"))
    print(f"BIO alignment: {tally['kept']} kept, {tally['merged']} merged, "
          f"{tally['degraded']} degraded out of {report['sentences']} sentences")
    print(f"residual span/name mismatches: {len(report['residual_mismatches'])}")
    print(f"vocabulary: {len(mappings[0])} items")
    for item in dropped:
        print(f"dropped dialogue {item['dialogue_id']} ({item['source']}): unpairable normalized/type")
    return 0


if __name__ == "__main__":
    sys.exit(main())
