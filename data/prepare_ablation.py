import json
import os

from configs.datasets import get_dataset, sr_path
from configs.model_config import DATA_DIR
from data.prepare_classification import build_context

SUFFIX_MAP = {
    (True, True):   "ablation_context_norm",
    (True, False):  "ablation_context_nonorm",
    (False, True):  "ablation_nocontext_norm",
    (False, False): "ablation_nocontext_nonorm",
}


def prepare_ablation(mode="dev", has_context=True, has_norm=True, output_dir=None, input_path=None, output_path=None, dataset=None,
                     window_size=3):
    spec = get_dataset(dataset)
    """
    生成消融实验数据，按症状逐条展开，每条包含上下文和标签。
    has_context: 是否拼接由 window_size 决定的上下文窗口。
    has_norm: 是否使用 $symptom|norm$ 标记；否则仅使用 $symptom$。
    """
    if output_dir is None:
        output_dir = os.path.join(DATA_DIR, "ablation")

    data_path = input_path or sr_path(spec, mode)
    result = []

    with open(data_path, "r", encoding="utf8") as fr:
        data_list = json.load(fr)

    for i, dialogue in enumerate(data_list):
        if not dialogue.get("symptom_norm"):
            continue
        speaker_prefix = dialogue["speaker"][0]
        sentence = dialogue["sentence"]

        for j, (l_range, r_range) in enumerate(dialogue["symptom_idx"]):
            l_range, r_range = int(l_range), int(r_range)
            symptom = dialogue["symptom"][j]
            label = dialogue["symptom_type"][j]

            if has_norm:
                norm = dialogue["symptom_norm"][j]
                marked = f"{speaker_prefix}:{sentence[:l_range]}${symptom}|{norm}${sentence[r_range:]}"
            else:
                marked = f"{speaker_prefix}:{sentence[:l_range]}${symptom}${sentence[r_range:]}"

            if has_context:
                context = build_context(marked, dialogue, data_list, i, window_size)
            else:
                context = marked

            result.append({"id": dialogue["id"], "context": context, "label": label})

    suffix = SUFFIX_MAP[(has_context, has_norm)]
    result_path = output_path or os.path.join(output_dir, f"{spec.sr_prefix}_{mode}_{suffix}.json")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=4)
    print(f"已生成消融输入 {mode}_{suffix} -> {result_path}")
    return result


if __name__ == "__main__":
    for m in ("train", "dev"):
        for has_context in (True, False):
            for has_norm in (True, False):
                prepare_ablation(mode=m, has_context=has_context, has_norm=has_norm)
