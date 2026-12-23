"""为KNSE对比实验构建(utterances, symptom, norm, label)三元组训练数据。

KNSE将症状状态识别形式化为自然语言推理（NLI）：
    premise    = 对话窗口文本（滑动窗口5轮，轮次间以[SEP]连接）
    hypothesis = 由症状（标准化名）填充的状态假设模板
    knowledge  = 该症状的一句话知识描述（knowledge_cache.json，可缺失）
    label      = absent(0) / present(1) / unknown(2)

窗口设置与论文4.1/4.3节一致：滑动窗口大小5轮utterance（目标轮 ± 各2轮，
对话边界处用L/N占位符补齐，与主实验约定一致）；每轮在编码阶段截断至
50 token，保证premise不超过BERT的256限制（见data_loader.KnseCollator）。
不插入$symptom|norm$标记——KNSE通过hypothesis携带症状信息，这是NLI
形式化与主实验状态分类器（显式标记）的关键差异，也是对比的意义所在。

输入：实验目录下的sr/{train,internal_val,official_dev}.json（句子级记录）
输出：--output-dir下的knse/{train,internal_val,official_dev}.json
      每条记录含utterances（轮次列表）与premise（[SEP]连接的可读形式）
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.datasets import add_dataset_argument, get_dataset  # noqa: E402


def build_window_utterances(dialogue, data_list, i, window_size):
    """论文4.1节的滑动窗口：目标轮 ± window_size轮，跨对话边界用占位符。"""
    utterances = []
    for offset in range(-window_size, window_size + 1):
        idx = i + offset
        if offset == 0:
            utterances.append(f"{dialogue['speaker'][0]}:{dialogue['sentence']}")
        elif 0 <= idx < len(data_list) and data_list[idx]["id"] == dialogue["id"]:
            utterances.append(f"{data_list[idx]['speaker'][0]}:{data_list[idx]['sentence']}")
        else:
            utterances.append(f"{'L' if offset < 0 else 'N'}{abs(offset)}")
    return utterances


def prepare_split(input_path, output_path, window_size=2):
    with open(input_path, "r", encoding="utf8") as fr:
        data_list = json.load(fr)

    result = []
    skipped = 0
    for i, dialogue in enumerate(data_list):
        if not dialogue.get("symptom_norm"):
            continue
        symptom_lst = dialogue.get("symptom", [])
        for j, (l_range, r_range) in enumerate(dialogue["symptom_idx"]):
            if j >= len(symptom_lst) or j >= len(dialogue["symptom_norm"]) or j >= len(dialogue["symptom_type"]):
                skipped += 1
                continue
            symptom = symptom_lst[j]
            norm = dialogue["symptom_norm"][j]
            label = str(dialogue["symptom_type"][j])
            utterances = build_window_utterances(dialogue, data_list, i, window_size)
            result.append({
                "id": dialogue["id"],
                "utterances": utterances,
                "premise": " [SEP] ".join(utterances),
                "symptom": symptom,
                "norm": norm,
                "label": label,
            })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf8") as fw:
        json.dump(result, fw, ensure_ascii=False, indent=2)
    print(f"KNSE {os.path.basename(input_path)} -> {output_path}（{len(result)} 条实例，跳过 {skipped} 条对齐异常）")
    return result


def main():
    parser = argparse.ArgumentParser(description="构建 KNSE 三元组训练/验证/评测数据。")
    add_dataset_argument(parser)
    parser.add_argument("--experiment-dir", default=None,
                        help="缺省时按数据集取默认实验目录")
    parser.add_argument("--window-size", type=int, default=2,
                        help="单侧轮数；2 对应论文 4.1 节的 5 轮滑动窗口（cwl-5）")
    parser.add_argument("--output-dir", default=None,
                        help="默认写入 --experiment-dir/knse/cwl-{1,3,5,7}")
    parser.add_argument("--splits", default="train,internal_val,official_dev")
    args = parser.parse_args()
    args.experiment_dir = args.experiment_dir or get_dataset(args.dataset).experiment_dir

    # 与data/experiment.py的CONTEXT_WINDOWS命名保持一致：radius -> cwl
    cwl = {0: 1, 1: 3, 2: 5, 3: 7}[args.window_size]
    output_dir = args.output_dir or os.path.join(args.experiment_dir, "knse", f"cwl-{cwl}")
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        input_path = os.path.join(args.experiment_dir, "sr", f"{split}.json")
        if not os.path.exists(input_path):
            print(f"跳过 {split}：{input_path} 不存在")
            continue
        prepare_split(input_path, os.path.join(output_dir, f"{split}.json"), args.window_size)


if __name__ == "__main__":
    main()
