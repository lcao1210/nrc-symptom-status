# 微调LLM参考条件（Qwen2.5-3B-Instruct + QLoRA）

训练一个rank-4 QLoRA适配器（3个epoch），直接从整段对话与受控词表预测
对话级症状→状态记录，作为监督式pipeline的微调对照。

## 步骤

1.构建SFT数据（sharegpt JSONL，落在`finetune/data/`）：

   ```bash
   python finetune/prepare_sft.py --dataset imcs-v2
   python finetune/prepare_sft.py --dataset cmdd
   ```

2.把JSONL目录拷进[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
   的`data/`，并将`dataset_info.snippet.json`合并进`data/dataset_info.json`。

3.用提供的配置训练（先改模型与输出路径）：

   ```bash
   llamafactory-cli train finetune/train_qwen25_3b_imcs_v2.yaml
   llamafactory-cli train finetune/train_qwen25_3b_cmdd.yaml
   ```

4.在官方评测集（及内部验证集）上评估：

   ```bash
   python finetune/evaluate_sft.py \
       --data finetune/data/imcs_v2_sft \
       --mappings datasets/raw/mappings.json \
       --base /path/to/Qwen2.5-3B-Instruct \
       --adapter outputs/qwen2.5-3b-imcs-v2-qlora/checkpoint-XXX
   ```

   省略`--adapter`即为基座模型zero-shot，用作区分适配器增益与基座能力的对照。

## 说明

- 两个语料的词表前缀长度不同（IMCS-V2 444项、CMDD 160项），因此
  `cutoff_len`分别为3328与3072；此设置下prompt均不会被截断。
- sm_75级GPU上`enable_liger_kernel`会导致失败，请在该级别卡上关闭。
- `prepare_sft.py`内嵌的prompt即实际训练用prompt。
