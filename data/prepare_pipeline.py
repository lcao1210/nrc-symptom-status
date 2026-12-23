import json
import os

from configs.datasets import get_dataset, sr_path
from configs.model_config import DATA_DIR
from data.prepare_classification import build_context


def prepare_pipeline(mode="dev", output_dir=None, input_path=None, output_path=None, window_size=3, dataset=None):
    spec = get_dataset(dataset)
    if output_dir is None:
        output_dir = os.path.join(DATA_DIR, "pipeline")

    data_path = input_path or sr_path(spec, mode)
    result = []

    with open(data_path, "r", encoding="utf8") as fr:
        data_list = json.load(fr)

    for i, dialogue in enumerate(data_list):
        speaker_prefix = dialogue["speaker"][0]
        raw_sentence = f"{speaker_prefix}:{dialogue['sentence']}"
        context = build_context(raw_sentence, dialogue, data_list, i, window_size)
        result.append({
            "id": dialogue["id"],
            "sentence_id": dialogue["sentence_id"],
            "speaker": dialogue["speaker"],
            "sentence": dialogue["sentence"],
            "context": context,
        })

    result_path = output_path or os.path.join(output_dir, f"{spec.sr_prefix}_{mode}_pipeline.json")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=4)
    print(f"已生成 pipeline 输入 {mode} -> {result_path}")
    return result


if __name__ == "__main__":
    for m in ("train", "dev"):
        prepare_pipeline(mode=m)
