# 运行脚本

先复制`configs/experiment.env.example`为`configs/experiment.env`并按本机改好
模型权重路径；脚本会自动source它。所有脚本都接受一个可选的run-tag参数用于区分目录。

| 脚本 | 用途 |
|---|---|
| `run_pipeline.sh` | 主实验：构建不可变数据目录，训练三种编码器pipeline、序列基线与参考基线，输出汇总（`runs/<dataset>-<tag>/summary.json`）|
| `run_nrc.sh` | NRC解码对照：复用主实验checkpoint，跑greedy / NRC（可加threshold变体）与配对bootstrap，产出`ablation/ablation_report.json` |
| `run_holdout.sh` | 留出整类诊断的交叉验证：逐折构建数据并运行ehealth pipeline（可加`NRC_PER_FOLD=true`）|
| `run_llm.sh` | Prompted LLM对照基准（需`LLM_API_URL`、`LLM_API_KEY`）|

典型顺序：

```bash
bash scripts/run_pipeline.sh demo        # 1.主实验
bash scripts/run_nrc.sh demo             # 2.解码对照（读取上一步的run目录）
bash scripts/run_holdout.sh              # 3.可选：按诊断留出
bash scripts/run_llm.sh                  # 4.可选：LLM对照
```

## 宽上下文窗口研究

9/11句窗口与默认1/3/5/7句用的是同一套代码，只需同时设置三个预算：

```bash
CONTEXT_WINDOWS=9,11 CONTEXT_MAX_CHARS=500 CLASSIFIER_MAX_LENGTH=512 \
CLASSIFIER_BATCH_SIZE=8 CLASSIFIER_GRAD_ACCUM=4 CLASSIFIER_EVAL_BATCH_SIZE=24 \
bash scripts/run_pipeline.sh wide
```

只重训状态分类器（复用已有NER/标准化checkpoint与数据）用
`python -m experiments.run_classifier --experiment-dir <数据目录> --run-dir <输出目录> --windows 9,11`。

其他分析工具见`analysis/README.md`；`experiments/nrc_report.py`可对
`pipeline.inference --decoder nrc`的产出做跨种子只读汇总。
