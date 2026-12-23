# 离线分析脚本

这些脚本只消费`experiments/run_nrc_ablation.py`产出的候选缓存
（每行一句，mention带`ner_score`(r)、候选`norm_score`(s)与`status_probs`(p)），
除少量脚本会导入`pipeline/nrc.py`的纯Python解码器外，不需要GPU。
请在仓库根目录运行，如`python analysis/tau_sweep.py`；每个脚本把JSON报告写到本目录。

环境变量：

- `NRC_RUN_DIR`：IMCS-V2运行目录（含`ablation/cache/`），默认`runs/experiment-imcs-v2`。
- `CMDD_RUN_DIR`：CMDD运行目录，默认`runs/experiment-cmdd`。生成方式：

  ```bash
  python -m data.experiment --dataset cmdd
  python -m experiments.run --dataset cmdd   # 或仅跑解码对照：
  python -m experiments.run_nrc_ablation --dataset cmdd \
      --experiment-dir datasets/experiment-cmdd --run-root runs/experiment-cmdd \
      --splits internal_val,official_dev --variants greedy,nrc
  ```

| 脚本 | 内容 | 输出 |
|---|---|---|
| `filter_comparison.py` | 内部验证集上调参的三类保留规则（span置信度阈值、联合分r*s*p阈值、margin比值阈值）在官方评测集上的得分；去掉发射门限（tau = 0）的重聚合；逐对话greedy→NRC迁移统计与数据集统计 | `filter_comparison.json` |
| `threshold_filter_figure.py` | span置信度阈值扫描曲线与NRC对比图及数据CSV，并对照上面的报告核验所选阈值 | `figure/threshold_filter_tuning.{png,pdf,svg}`、`threshold_filter_tuning_source.csv` |
| `lssi_paired_bootstrap.py` | 句级（LSSI）NRC对greedy的按句配对bootstrap，逐种子 | `lssi_paired_bootstrap.json` |
| `temperature_scaling.py` | 每个阶段（r、s、p）在内部验证集上拟合一个温度，用冻结的NRC规则重解码官方评测集 | `temperature_scaling_report.json` |
| `cmdd_filter_comparison.py` | 第二语料上的同协议分析：调参的联合分/margin过滤器与tau = 0消融 | `filters_tau0_report.json` |
| `tau_sweep.py` | 发射门限敏感性：两个语料上greedy与NRC在tau = 0.0～0.9的重聚合 | `tau_sweep_report.json` |
| `joint_score_threshold.py` | 联合分阈值扫描（零训练基线），并核验theta = 1即NRC解码器的复现性 | 终端报告与图 |
| `confusion_heatmap.py` | 逐种子状态混淆矩阵面板图 | PNG |
| `threshold_filter_tuning.py` | 从解码对照日志解析`[tune]`行并画图 | PNG |

锚点说明：`temperature_scaling.py`与`tau_sweep.py`内置了主run的逐种子
greedy/NRC GSSI数值，若缓存复现不出这些值会直接报错，因此发布出的对比数字
可以只凭随仓库缓存重新推导。
