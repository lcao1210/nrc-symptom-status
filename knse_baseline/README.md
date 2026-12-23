# KNSE对比基线

KNSE（Chen et al., Findings of ACL 2023）的复现，作为状态决策对比基线。
共享主实验的NER + 标准化前端，仅将状态决策替换为NLI模块
（premise + hypothesis + knowledge三元组），端到端复用同一聚合规则与
LSSI/GSSI评测口径。未找到官方开源代码，本复现按KNSE原文实现。

## 文件说明

| 文件 | 说明 |
|---|---|
| `model.py` | KNSE模型（话轮聚合 + SA/CA + BiGRU；soft/hard prompt）|
| `data_loader.py` | 三元组编码与批处理（每轮 ≤50 token，窗口 ≤5轮，premise ≤256）|
| `prepare_knse.py` | 从实验数据构建三元组训练集（5轮滑动窗口，目标轮居中）|
| `knowledge.py` / `build_knowledge.py` | 症状知识缓存读取 / 通过LLM批量生成缓存 |
| `train.py` / `inference.py` | 训练 / 端到端推理与评测入口（训练默认11GB显存配置：batch 16 x累积4 + AMP）|
| `report.py` | 跨种子汇总（mean±sd），生成`report/knse_report.json` |
| `run_train.sh` / `run_inference.sh` | 训练 / 推理脚本，默认多卡按种子轮转并行（单卡设`GPUS=0`）|

## 用法（在仓库根目录执行）

```bash
# 1.（可选）生成症状知识缓存；LLM_API_URL/LLM_API_KEY/LLM_MODEL从
#    configs/experiment.env读取，详见build_knowledge.py文件头
python knse_baseline/build_knowledge.py

# 2.训练：EXPERIMENT_DIR缺省时自动创建datasets/knse-exp-<时间戳>
#    并从datasets/raw生成数据；指向已有实验目录则直接复用
bash knse_baseline/run_train.sh

# 3.推理：需要主实验的NER与标准化checkpoint，结束后自动生成结果JSON
NER_CHECKPOINT=runs/experiment-imcs-v2/pipelines/ehealth/seed-0042/checkpoints/ner \
NORM_CHECKPOINT=runs/experiment-imcs-v2/pipelines/ehealth/seed-0042/checkpoints/normalizer-bge \
KNSE_RUN_DIR=runs/knse-ehealth-<时间戳> \
KNSE_AGGREGATORS=max_confidence,latest_mention,majority_vote,mean_probability \
bash knse_baseline/run_inference.sh
```

推理结束后自动运行`report.py`（`REPORT=0`关闭），输出
`<KNSE_RUN_DIR>/report/knse_report.json`：
`knse.<aggregator>.lssi/gssi/gsi`为 "0.xxxx $\pm$ 0.xxxx" 格式化结果，
`knse_window_macro_f1`为窗口级Macro-F1，`summary`/`records`为数值明细与来源。

## 常用环境变量

- 训练：`MODEL_NAME`（bert/medbert/ehealth，默认ehealth）、`EXPERIMENT_DIR`、
  `KNSE_SEEDS`（默认42,43,44,45,46）、`KNSE_WINDOW_SIZE`（默认2，即5轮窗口）、
  划分参数`KNSE_SPLIT_SEED/KNSE_VALIDATION_FRACTION/KNSE_TRAIN_FRACTION/KNSE_OFFICIAL_DIALOGUE_LIMIT`、
  `KNOWLEDGE_CACHE`（缺省时按空知识训练，等价原文w/o knowledge消融）。
  超参默认与KNSE原文一致（batch=64、lr=1e-5、epochs=20、soft prompt a=10/b=5），
  全部见`model.py`的`KnseHparams`。
- 推理：`KNSE_SPLIT`（默认official_dev）、`KNSE_HYPOTHESIS_TERM`（norm/mention，
  默认norm）、`GPUS`（多卡并行）。
