import json
import os

from configs.datasets import get_dataset, sr_path
from configs.model_config import DATA_DIR
from utils.context import SUPERVISED_CONTEXT_MAX_CHARS, compact_context_parts

def _format_context_item(data_list, i, offset):
    idx = i + offset
    if 0 <= idx < len(data_list) and data_list[idx]["id"] == data_list[i]["id"]:
        item = data_list[idx]
        return item["speaker"][0] + ":" + item["sentence"]
    return f"{'L' if offset < 0 else 'N'}{abs(offset)}"


def build_context(sentence, dialogue, data_list, i, window_size, max_chars=SUPERVISED_CONTEXT_MAX_CHARS):
    """构建所有模型共用的、带说话人标记的固定对话窗口。"""
    parts = []
    for offset in range(-window_size, window_size + 1):
        parts.append(sentence if offset == 0 else _format_context_item(data_list, i, offset))
    return compact_context_parts(parts, window_size, max_chars)


def prepare_classification(mode="train", output_dir=None, input_path=None, output_path=None, window_size=3, dataset=None):
    spec = get_dataset(dataset)
    if output_dir is None:
        output_dir = DATA_DIR
    data_path = input_path or sr_path(spec, mode)
    result = []

    with open(data_path, "r", encoding="utf8") as fr:
        data_list = json.load(fr)

    for i, dialogue in enumerate(data_list):
        if not dialogue.get("symptom_norm"):
            continue
        for j, (l_range, r_range) in enumerate(dialogue["symptom_idx"]):
            l_range, r_range = int(l_range), int(r_range)
            norm = dialogue["symptom_norm"][j]
            symptom = dialogue["symptom"][j]
            label = dialogue["symptom_type"][j]
            speaker_prefix = dialogue["speaker"][0]
            marked = f"{speaker_prefix}:{dialogue['sentence'][:l_range]}${symptom}|{norm}${dialogue['sentence'][r_range:]}"
            context = build_context(marked, dialogue, data_list, i, window_size)
            result.append({"id": dialogue["id"], "context": context, "label": label})

    result_path = output_path or os.path.join(output_dir, "classification", f"{spec.sr_prefix}_{mode}_clf.json")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=4)
    print(f"已生成状态分类输入 {mode} -> {result_path}")
    return result


if __name__ == "__main__":
    for m in ("train", "dev"):
        prepare_classification(mode=m)
