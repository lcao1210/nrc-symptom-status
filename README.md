[English](README_en.md) | 中文

# NRC：中文临床对话症状状态抽取的Null Rejection Competition解码器

症状状态抽取要回答：对话中每个受控词表症状是未出现（0）、出现（1），还是
状态无法从上下文判定（2），并且不预设症状一定被显式提及。本仓库实现一条三段式
pipeline，其最后一段是**NRC解码器**：每个检出的片段必须先赢过显式的
"无病症"（null）选项才会被输出。

## 方法

pipeline对每个话轮依次做三件事：

1. **提及识别**：GlobalPointer NER头产出片段，带置信度r ∈ (0, 1)。
2. **标准化**：先用BM25或BGE稠密召回检索受控词候选，再由BGE交叉编码
   重排器打分，最优候选带置信度s。
3. **状态分类**：上下文窗口BERT分类器在当前话轮及前后相邻话轮（默认7句
   窗口）上输出三分类后验，取argmax状态的p。

NRC解码器替换了"检出即保留"的常规规则：对每个片段，最优候选的
`log r + log s + log p`与null选项`log(1 - r)`竞争，null胜出即拒绝该
候选。由于各层相互独立，beam=1即为精确解（[pipeline/nrc.py](pipeline/nrc.py)）。
对话级将同一症状的多个提及聚合（默认取最大置信度），再用发射
门限tau = 0.5过滤低置信症状。

| 量 | 定义 | 代码 |
|---|---|---|
| r | 片段置信度，GlobalPointer片段logit的sigmoid | `pipeline/inference.py`的`ner_predict()` |
| s | 标准化置信度，交叉编码器二分类logits的softmax | 同文件`norm_predict()` |
| p | 状态后验，三分类logits的softmax | 同文件`clf_predict()` |
| 竞争规则 | 当且仅当`log r + log s + log p >= log(1 - r)`保留 | `pipeline/nrc.py` |
| 聚合与tau门限 | 最大置信度 / 最近提及 / 多数投票 / 平均概率 | `utils/metrics.py`的`aggregate_predictions()` |

全部prompt（zero/few-shot/CoT、分步与三段式LLM协议、微调模板）都在源码
里：`llm/prompts.py`、`llm/prompt_examples.py`、`finetune/prepare_sft.py`。

## 目录结构

| 目录 | 内容 |
|---|---|
| `configs/` | 数据集注册表（`datasets.py`）、模型路径（`model_config.py`）、`experiment.env.example` |
| `data/` | 原始数据处理、划分与上下文构建（`experiment.py`）、留出整类诊断协议（`prepare_holdout.py`）|
| `datasets/` | 原始语料JSON（`raw/` IMCS-V2、`raw_cmdd/` CMDD含转换器）、示例划分清单、`verify_stats.py` |
| `embeddings/` | BGE稠密编码与交叉编码器封装 |
| `models/` | GlobalPointer NER、标准化召回/重排、状态分类器（`ablation/`组件变体）、`sequence_baselines.py`（LSTM/RCNN/TextCNN）、`official_imcs_sr_baselines.py`（BERT-MLC/BERT-MTL）|
| `pipeline/` | 端到端推理：`inference.py`（产出r、s、p）、`nrc.py`（NRC解码器）|
| `llm/` | Prompted LLM对照：zero/few-shot/CoT、分步与三段式协议、评测 |
| `knse_baseline/` | KNSE复现（知识构建、训练、推理，见其README）|
| `finetune/` | QLoRA微调参考条件：SFT数据构建、LLaMA-Factory配置、评测（见其README）|
| `experiments/` | 驱动：`run.py`（主实验）、`run_nrc_ablation.py`（greedy/NRC/阈值对照与配对bootstrap）、`run_classifier.py`（宽窗口分类器研究）、`nrc_report.py`、`statistics.py`、`error_analysis.py` |
| `scripts/` | 四个运行入口，见`scripts/README.md` |
| `analysis/` | 基于冻结候选缓存的离线分析（见其README）|
| `utils/`、`visualization/` | 指标、日志；混淆矩阵与错例图 |

## 环境准备

要求Linux、至少一张CUDA GPU（开发环境4 x 2080 Ti，11 GB）、Python 3.10，
安装`pip install -r requirements.txt`。

1.配置：

   ```bash
   cp configs/experiment.env.example configs/experiment.env   # GPU、路径、API key
   ```

2.把预训练编码器放进`MODELS_BASE_DIR`（默认`models_local/`），子目录名可
   通过`configs/model_config.py`的环境变量覆盖：
   `bertwwmext_base_chinese/`、`medbert-base-wwm-chinese/`、`ehealth/`、
   `bge-base-zh/`、`bge-reranker-base/`。

3.数据。请自行注册语料并把官方JSON放到`datasets/`下：

   - **IMCS-V2**（主语料）：IMCS评测官方发布的
     `datasets/raw/IMCS-V2_{train,dev,test}.json`。444项受控词表
     `datasets/raw/mappings.json`已随仓库提供。官方dev为最终评测集；
     内部验证集是从去重后训练集按对话切出的15%（种子42）。
   - **CMDD**（第二语料）：`datasets/raw_cmdd/`放原始导出，运行
     `python datasets/raw_cmdd/convert_cmdd_to_v2_format.py`转换；目标格式
     `CMDD_{train,dev,test}.json`与160项`mappings.json`已提供。
     官方dev/test分别作内部验证与最终评测。

   自检：`python datasets/verify_stats.py`（IMCS-V2）；
   `DATASET_PREFIX=CMDD_ DATA_DIR_RAW=datasets/raw_cmdd python datasets/verify_stats.py`（CMDD）。

## 快速开始

```bash
bash scripts/run_pipeline.sh demo    # 主实验：三种编码器 + 各基线
bash scripts/run_nrc.sh demo         # greedy对NRC的解码对照（含配对bootstrap）
bash scripts/run_holdout.sh          # 留出整类诊断的交叉验证
bash scripts/run_llm.sh              # Prompted LLM对照（需OpenAI兼容接口）
```

环境变量、宽上下文窗口研究（9/11句）与逐种子协议见`scripts/README.md`；
每个阶段也都可直接以模块运行（`python -m data.experiment`、
`python -m experiments.run`、`python -m experiments.run_nrc_ablation`等）。
默认可训练配置使用5个种子（42到46）；多种子聚合、异常种子审计与
bootstrap置信区间见`python -m experiments.statistics`。

## 说明

- tau = 0.5的发射门限全局固定；7句上下文窗口与最大置信度聚合是解码对照
  的默认，主实验则按内部验证在1/3/5/7句窗口与四条聚合规则中选取；tau敏感性
  见`analysis/tau_sweep.py`，宽窗口用法见`scripts/README.md`。
- 离线分析用的候选缓存由`experiments/run_nrc_ablation.py`逐种子生成一次
  （`--splits internal_val,official_dev`）。
- 第三方语料仍受其原始许可与使用条款约束，再分发限制见各语料注册页。
