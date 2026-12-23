"""汇总KNSE实验结果为单一JSON报告。

读取run_inference.sh产生的评测文件（eval/seed-<seed>/metrics_*.json）与
训练元数据（checkpoints/seed-<seed>/knse_config.json），按聚合规则跨种子
汇总mean±sd，输出唯一文件report/knse_report.json：

  "knse"——按knse.<aggregator>.lssi / gssi / gsi组织的
                             格式化结果，取值为 "0.xxxx $\\pm$ 0.xxxx"
                             （4位小数分数，与sequence./official_imcs_sr./llm.
                             各块一致）；
  "knse_window_macro_f1"——窗口级状态分类Macro-F1（mean±sd，同上格式）；
  "summary"——各聚合规则的数值mean/sd与种子数（供程序复核）；
  "records"——每个(seed, aggregator)的原始指标与来源文件路径。

统计口径：mean±sd（样本标准差，ddof=1；种子数 <2时sd记0.0000并标注）。
显著性检验（配对bootstrap）沿用主实验的既有工具，不在本脚本范围内。
"""

import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALL_AGGREGATORS = ["max_confidence", "latest_mention", "majority_vote", "mean_probability"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
FORMATTED_AGGREGATOR_NAMES = {
    "max_confidence": "max_confidence",
    "latest_mention": "latest_mention",
    "majority_vote": "majority_vote",
    "mean_probability": "mean_probability",
}


def fmt(values):
    """mean±sd的数值风格：0.xxxx $\\pm$ 0.xxxx。"""
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return f"{mean:.4f} $\\pm$ {sd:.4f}"


def find_metrics(eval_dir, aggregator):
    """定位eval/seed-<s>/ 下指定聚合规则的metrics json（多个时取最新）。"""
    candidates = sorted(
        glob.glob(os.path.join(eval_dir, f"metrics_*_{aggregator}.json")),
        key=os.path.getmtime,
    )
    return candidates[-1] if candidates else None


def collect(run_dir, seeds, aggregators):
    """收集每个(seed, aggregator)的指标与训练窗口级F1。"""
    records, missing = [], []
    for seed in seeds:
        eval_dir = os.path.join(run_dir, "eval", f"seed-{seed}")
        ckpt_meta_path = os.path.join(run_dir, "checkpoints", f"seed-{seed}", "knse_config.json")
        window_f1 = None
        if os.path.exists(ckpt_meta_path):
            with open(ckpt_meta_path, "r", encoding="utf-8") as fr:
                window_f1 = json.load(fr).get("window_macro_f1")
        for aggregator in aggregators:
            metrics_path = find_metrics(eval_dir, aggregator) if os.path.isdir(eval_dir) else None
            if metrics_path is None:
                missing.append((seed, aggregator))
                continue
            with open(metrics_path, "r", encoding="utf-8") as fr:
                metrics = json.load(fr)
            records.append({
                "seed": seed,
                "aggregator": aggregator,
                "metrics_path": metrics_path,
                "window_macro_f1": window_f1,
                "local": metrics.get("local", {}),
                "global": metrics.get("global", {}),
            })
    return records, missing


def aggregate(records, aggregators):
    """按聚合规则汇总数值mean/sd与格式化字符串。"""
    summary, formatted = {}, {}
    for aggregator in aggregators:
        subset = [record for record in records if record["aggregator"] == aggregator]
        if not subset:
            continue

        def columns(block, key):
            return [record[block].get(key) for record in subset]

        status = [record["global"].get("symptom_status") or {} for record in subset]
        sym_only = [record["global"].get("symptom_only") or {} for record in subset]
        numeric = {
            "n_seeds": len(subset),
            "seeds": [record["seed"] for record in subset],
            "window_macro_f1": [record["window_macro_f1"] for record in subset],
            "lssi": {"precision": columns("local", "precision"),
                     "recall": columns("local", "recall"),
                     "f1": columns("local", "f1")},
            "gssi": {"precision": [item.get("precision") for item in status],
                     "recall": [item.get("recall") for item in status],
                     "f1": [item.get("f1") for item in status]},
            "gsi_f1": [item.get("f1") for item in sym_only],
        }
        summary[aggregator] = numeric
        name = FORMATTED_AGGREGATOR_NAMES.get(aggregator, aggregator)
        formatted[name] = {
            "lssi": fmt(numeric["lssi"]["f1"]),
            "gssi": fmt(numeric["gssi"]["f1"]),
            "gsi": fmt(numeric["gsi_f1"]),
        }
    return summary, formatted


def main():
    parser = argparse.ArgumentParser(description="汇总 KNSE 结果，生成单一 JSON 报告。")
    parser.add_argument("--run-dir", required=True, help="KNSE_RUN_DIR（含 checkpoints/ 与 eval/）")
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--aggregators", default=",".join(ALL_AGGREGATORS))
    parser.add_argument("--output-dir", default=None, help="默认 <run-dir>/report")
    args = parser.parse_args()

    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    aggregators = [item.strip() for item in args.aggregators.split(",") if item.strip()]
    output_dir = args.output_dir or os.path.join(args.run_dir, "report")

    records, missing = collect(args.run_dir, seeds, aggregators)
    if missing:
        print(f"警告：{len(missing)} 个 (seed, aggregator) 缺少评测文件，已跳过：")
        for seed, aggregator in missing:
            print(f"  seed-{seed} / {aggregator}")
    if not records:
        print(f"错误：{args.run_dir}/eval 下未找到任何 metrics json，请先运行 run_inference.sh。")
        sys.exit(1)

    summary, formatted = aggregate(records, aggregators)
    window_f1 = [record["window_macro_f1"] for record in records if record["window_macro_f1"] is not None]
    report = {
        "knse": formatted,
        "knse_window_macro_f1": fmt(window_f1),
        "summary": summary,
        "records": records,
    }
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "knse_report.json")
    with open(report_path, "w", encoding="utf-8") as fw:
        json.dump(report, fw, ensure_ascii=False, indent=2)

    print(f"报告已生成：{report_path}")
    print("报告字段路径：")
    for name, metrics in formatted.items():
        print(f"  knse.{name}.lssi = {metrics['lssi']}")
        print(f"  knse.{name}.gssi = {metrics['gssi']}")
        print(f"  knse.{name}.gsi  = {metrics['gsi']}")


if __name__ == "__main__":
    main()
