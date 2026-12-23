import json
import os

from configs.datasets import add_dataset_argument, get_dataset, raw_split_path, sr_path
from configs.model_config import DATA_DIR


def get_symptom(sentence, BIO_label):
    symptom_lst = []
    symptom_idx_lst = []
    symptom_start_idx_lst = []
    BIO_label = BIO_label.split(" ")
    for i, label in enumerate(BIO_label):
        if label == "B":
            symptom_start_idx_lst.append(i)
    for start_idx in symptom_start_idx_lst:
        end_idx = len(BIO_label)
        for idx in range(start_idx + 1, len(BIO_label)):
            if BIO_label[idx] in ("B", "O"):
                end_idx = idx
                break
        symptom = sentence[start_idx:end_idx]
        symptom_lst.append(symptom)
        symptom_idx_lst.append([start_idx, end_idx])
    return symptom_lst, symptom_idx_lst


def process_raw(mode="train", output_dir=None, raw_path=None, output_path=None, dataset=None):
    """将一个原始划分转换为句子级记录，且不修改原始数据文件。"""
    spec = get_dataset(dataset)
    if output_dir is None:
        output_dir = DATA_DIR

    data_path = raw_path or raw_split_path(spec, mode)
    result = []

    with open(data_path, "r", encoding="utf8") as fr:
        data_dict = json.load(fr)

    for key, value in data_dict.items():
        for dialogue in value["dialogue"]:
            dialogue_dict = {
                "id": key,
                "sentence_id": dialogue["sentence_id"],
                "sentence": dialogue["sentence"],
                "speaker": dialogue["speaker"],
            }
            if mode == "test":
                result.append(dialogue_dict)
                continue

            BIO_label_lst = []
            BIO_label = dialogue["BIO_label"]
            for label in BIO_label.split(" "):
                if not label.endswith("Symptom"):
                    BIO_label_lst.append("O")
                else:
                    BIO_label_lst.append(label[0])
            BIO_label = " ".join(BIO_label_lst)
            dialogue_dict["BIO_label"] = BIO_label

            symptom_lst, symptom_idx_lst = get_symptom(dialogue["sentence"], BIO_label)
            dialogue_dict["symptom"] = symptom_lst
            dialogue_dict["symptom_norm"] = dialogue["symptom_norm"]
            dialogue_dict["symptom_idx"] = symptom_idx_lst
            dialogue_dict["symptom_type"] = dialogue["symptom_type"]
            result.append(dialogue_dict)

    output_path = output_path or sr_path(spec, mode, output_dir)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=4)
    print(f"已处理 {mode} -> {output_path}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="把原始数据集划分转换为句子级记录。")
    add_dataset_argument(parser)
    arguments = parser.parse_args()
    for m in ("train", "dev", "test"):
        process_raw(mode=m, dataset=arguments.dataset)
