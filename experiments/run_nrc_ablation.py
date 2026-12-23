#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""针对贪心与调阈值基线对NRC解码器做消融。

上游NER、标准化和局部状态模型每个seed/split只运行一次，构建单候选
缓存（top-1标准化、argmax状态）。评估阶段再对同一缓存按三种条件解码：

  greedy无条件保留候选，配合max-confidence池化
  nrc让null节点在局部得分上与候选竞争，弱span在对话级池化
             前即被拒绝
  threshold仅当span置信度超过全局阈值tau才保留候选；tau在内部
             验证集上逐seed扫描固定网格，取GSSI最优

早期的多候选设计（norm top-k x status top-k网格）在全因子消融后未见
增益，已移除。解码器不搜索NER span边界。旧多候选运行写出的缓存仍
可读：解码器对每个mention只保留最强候选。
"""

import argparse
import json
import os
import random
import statistics
import sys
from collections import defaultdict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# 解码器对比。所有变体共用同一份单候选上游缓存
#（top-1标准化、argmax状态）：
#   greedy无条件保留候选（旧版基线）
#   nrc让null拒绝节点与候选竞争
#   threshold仅当span置信度超过全局阈值tau才保留候选，
#              tau在内部验证集上逐seed调优
# 各配对将NRC与两个基线分相对比。
ALL_VARIANTS = ("greedy", "nrc", "threshold")
DEFAULT_VARIANTS = "greedy,nrc,threshold"
DEFAULT_THRESHOLD_GRID = (
    "0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90"
)
TUNING_SPLIT = "internal_val"


# --------------------------------------------------------------------------
# 缓存构建（GPU）与复用
# --------------------------------------------------------------------------

def build_candidate_cache(args, split, out_path):
    from pipeline.inference import PipelineInference
    from utils.tqdm_log import tqdm_log

    pipeline_file = os.path.join(
        args.experiment_dir,
        "pipeline",
        f"cwl-{args.context_window}",
        f"{split}.json",
    )
    with open(pipeline_file, "r", encoding="utf8") as fr:
        test_data = json.load(fr)

    # ``decoder``只控制解码方式。predict_one仍会产出所有变体需要的
    # 完整mention缓存。
    pipeline = PipelineInference(
        model_name=args.model,
        recaller=args.recaller,
        ner_checkpoint=args.ner_checkpoint,
        norm_checkpoint=args.norm_checkpoint,
        clf_checkpoint=args.clf_checkpoint,
        decoder="nrc",
        ner_top_k=args.ner_top_k,
        dataset=args.dataset,
    )
    pipeline.build_model()
    rows = []
    for data in tqdm_log(test_data, desc=f"candidates[{split}]"):
        result = pipeline.predict_one(data)
        rows.append({
            "id": str(result["id"]),
            "sentence_id": result.get("sentence_id", -1),
            "sentence": result.get("sentence", ""),
            "speaker": result.get("speaker", ""),
            "mentions": result.get("mentions", []),
        })
    del pipeline
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    with open(out_path, "w", encoding="utf8") as fw:
        json.dump(rows, fw, ensure_ascii=False)
    return rows


def load_cache(path):
    with open(path, "r", encoding="utf8") as fr:
        return json.load(fr)


# --------------------------------------------------------------------------
# 评估辅助函数
# --------------------------------------------------------------------------

def aggregate(result_lst, strategy, threshold=0.5):
    from utils.metrics import aggregate_predictions
    return aggregate_predictions(result_lst, threshold=threshold, strategy=strategy)


def _set_f1(pred, gold):
    if not pred and not gold:
        return 1.0
    correct = len(pred & gold)
    precision = correct / len(pred) if pred else 0.0
    recall = correct / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def per_dialogue_pair_scores(global_pred, raw_labels, norm_dict):
    """返回逐对话GSSI/GSI行，供配对bootstrap重采样使用。"""
    rows = []
    for did, content in raw_labels.items():
        gold = content["implicit_info"]["Symptom"]
        if not gold:
            continue
        gold_pairs = {norm_dict[sym] * 3 + int(res) for sym, res in gold.items()}
        gold_syms = {norm_dict[sym] for sym in gold}
        pred = global_pred.get(did, global_pred.get(str(did), {}))
        pred_pairs = {
            norm_dict[sym] * 3 + int(res)
            for sym, res in pred.items()
            if sym in norm_dict
        }
        pred_syms = {norm_dict[sym] for sym in pred if sym in norm_dict}
        rows.append({
            "dialogue_id": str(did),
            "gssi_f1": _set_f1(pred_pairs, gold_pairs),
            "gsi_f1": _set_f1(pred_syms, gold_syms),
        })
    return rows


def paired_bootstrap(rows_a, rows_b, key, n_resamples, rng):
    """对metric(a) - metric(b)做配对bootstrap。"""
    assert len(rows_a) == len(rows_b)
    n = len(rows_a)
    if n == 0:
        return None
    observed = sum(row[key] for row in rows_a) / n - sum(row[key] for row in rows_b) / n
    deltas = []
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        a = sum(rows_a[i][key] for i in indices) / n
        b = sum(rows_b[i][key] for i in indices) / n
        deltas.append(a - b)
    deltas.sort()
    lo = deltas[int(0.025 * n_resamples)]
    hi = deltas[min(int(0.975 * n_resamples), n_resamples - 1)]
    le_zero = sum(delta <= 0 for delta in deltas)
    ge_zero = sum(delta >= 0 for delta in deltas)
    p_value = min(1.0, 2.0 * min(le_zero, ge_zero) / n_resamples)
    return {
        "delta": observed,
        "ci95": [lo, hi],
        "p_value": p_value,
    }


def greedy_turn(item):
    """从候选缓存复现局部贪心基线。"""
    norm, clf, prob, probs = [], [], [], []
    for mention in item.get("mentions", []):
        candidates = mention.get("candidates") or []
        if not candidates:
            continue
        selected = max(candidates, key=lambda candidate: candidate["norm_score"])
        norm.append(selected["norm"])
        clf.append(int(selected["status"]))
        prob.append(float(selected["status_prob"]))
        probs.append([float(value) for value in selected["status_probs"]])
    return {
        "id": item["id"],
        "sentence_id": item.get("sentence_id", -1),
        "sentence": item.get("sentence", ""),
        "norm": norm,
        "clf": clf,
        "prob": prob,
        "probs": probs,
    }


def threshold_turn(item, tau):
    """带全局span置信度阈值tau的贪心解码。"""
    filtered = {
        "id": item["id"],
        "sentence_id": item.get("sentence_id", -1),
        "sentence": item.get("sentence", ""),
        "mentions": [
            mention for mention in item.get("mentions", [])
            if float(mention.get("ner_score", 0.5)) >= tau
        ],
    }
    return greedy_turn(filtered)


def tune_threshold(cache_rows, raw_labels, norm_dict, args, aggregator):
    """在内部验证集上扫描tau；返回GSSI最优的(tau, gssi)。

    GSSI并列时取更大的tau（过滤更严格）。
    """
    from utils.metrics import evaluate_global

    scan = []
    for tau in args.threshold_values:
        result_lst = [threshold_turn(item, tau) for item in cache_rows]
        global_pred = aggregate(result_lst, aggregator)
        scores = evaluate_global(
            global_pred, raw_labels, norm_dict, skip_empty_gold=True,
        )
        gssi = scores["symptom_status"]["f1"]
        print(f"    tau={tau:.2f}: internal-validation GSSI={gssi:.4f}", flush=True)
        scan.append((tau, gssi))
    best_tau, best_gssi = max(scan, key=lambda pair: (pair[1], pair[0]))
    return best_tau, best_gssi


def decode_nrc_rows(cache_rows, desc=None):
    """在null节点启用的情况下，从共享缓存解码每个对话。

    传入``desc``会启用轮次级tqdm进度条；每个对话按自身轮次数推进，
    速率以turns/秒显示。
    """
    from pipeline.nrc import decode_dialogue
    from utils.tqdm_log import tqdm_log

    grouped = defaultdict(list)
    for item in cache_rows:
        grouped[str(item["id"])].append(dict(item))
    dialogue_groups = sorted(
        grouped.values(),
        key=lambda turns: int(turns[0].get("sentence_id", 0)),
    )
    progress = tqdm_log(
        dialogue_groups,
        desc=desc or "decode[nrc]",
        total=len(cache_rows),
        unit="turn",
    )
    decoded_rows = []
    for turns in dialogue_groups:
        turns.sort(key=lambda turn: int(turn.get("sentence_id", 0)))
        for turn_index, turn in enumerate(turns):
            turn["turn_index"] = turn_index
        decoded, _ = decode_dialogue(turns, decoder_name="nrc")
        decoded_rows.extend(decoded)
        progress.update(len(turns))
    progress.close()

    by_key = {
        (str(row["id"]), str(row["sentence_id"])): row
        for row in decoded_rows
    }
    return [
        by_key[(str(item["id"]), str(item["sentence_id"]))]
        for item in cache_rows
    ]


def build_result_lst(name, cache_rows, tau=None, desc=None):
    """把缓存行按单个变体解码为逐轮局部预测。

    解码输出与聚合规则无关，因此每个(seed, split)只算一次，供各规则复用。
    """
    if name == "greedy":
        return [greedy_turn(item) for item in cache_rows]
    if name == "nrc":
        return decode_nrc_rows(cache_rows, desc=desc)
    if name == "threshold":
        if tau is None:
            raise ValueError("threshold variant requires a tuned tau")
        return [threshold_turn(item, tau) for item in cache_rows]
    raise ValueError(f"Unknown ablation variant: {name}")


def score_result_lst(name, result_lst, aggregator, raw_labels, sr_labels, norm_dict):
    """按单一规则聚合逐轮预测并对结果评分。"""
    from utils.metrics import evaluate_global, evaluate_local

    global_pred = aggregate(result_lst, aggregator)
    _, _, local_f1 = evaluate_local(result_lst, sr_labels, norm_dict)
    global_scores = evaluate_global(
        global_pred,
        raw_labels,
        norm_dict,
        skip_empty_gold=True,
    )
    return {
        "variant": name,
        "LSSI": local_f1,
        "GSSI": global_scores["symptom_status"]["f1"],
        "GSI": global_scores["symptom_only"]["f1"],
        "per_dialogue": per_dialogue_pair_scores(global_pred, raw_labels, norm_dict),
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def parse_args():
    from configs.datasets import add_dataset_argument

    parser = argparse.ArgumentParser(
        description="NRC decoder ablation: NRC vs greedy vs tuned threshold."
    )
    add_dataset_argument(parser)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--model", choices=["bert", "medbert", "ehealth"], default="ehealth")
    parser.add_argument("--recaller", choices=["bge", "bm25"], default="bge")
    parser.add_argument("--context-window", type=int, default=7)
    parser.add_argument(
        "--aggregator",
        choices=["max_confidence", "latest_mention", "majority_vote", "mean_probability"],
        default="max_confidence",
    )
    parser.add_argument(
        "--aggregators",
        default=None,
        help="comma list of dialogue-level aggregation rules to ablate in one "
             "run (subset of max_confidence,latest_mention,majority_vote,"
             "mean_probability); defaults to the single --aggregator value",
    )
    parser.add_argument("--splits", default="official_dev")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--cache-dir", default=None,
                        help="candidate cache directory; defaults to <out-dir>/cache. "
                             "Set it to share one cache across sweep output dirs.")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--ner-top-k", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--rng-seed", type=int, default=20260903)
    parser.add_argument(
        "--variants",
        default=DEFAULT_VARIANTS,
        help=f"comma list of decoder variants; subset of {ALL_VARIANTS}",
    )
    parser.add_argument(
        "--threshold-grid",
        default=DEFAULT_THRESHOLD_GRID,
        help="comma list of tau values scanned on internal validation for the "
             "threshold baseline",
    )
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(args.run_root, "ablation")
    # 缓存只存上游推理输出（NER span、标准化候选和状态概率），
    # 因此精简后的各解码器变体可以共享同一份缓存。
    args.cache_dir = args.cache_dir or os.path.join(args.out_dir, "cache")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    args.variant_list = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in args.variant_list if v not in ALL_VARIANTS]
    if unknown:
        parser.error(f"Unknown variants: {unknown}; choose from {ALL_VARIANTS}")
    args.threshold_values = [
        float(value) for value in args.threshold_grid.split(",") if value.strip()
    ]
    args.aggregator_list = [
        rule.strip() for rule in (args.aggregators or "").split(",") if rule.strip()
    ] or [args.aggregator]
    known_rules = (
        "max_confidence", "latest_mention", "majority_vote", "mean_probability",
    )
    unknown_rules = [rule for rule in args.aggregator_list if rule not in known_rules]
    if unknown_rules:
        parser.error(f"Unknown aggregators: {unknown_rules}; choose from {known_rules}")
    return args


def seed_dir_for(run_root, seed):
    return os.path.join(run_root, f"seed-{int(seed):04d}")


def _format_metric(entry):
    if not entry:
        return "—"
    return f"{entry['mean']:.4f} ± {entry['std']:.4f}"


def _format_bootstrap(label, entries):
    entries = [entry for entry in entries if entry]
    if not entries:
        return None
    mean_delta = statistics.fmean(entry["delta"] for entry in entries)
    significant = sum(entry["p_value"] < 0.05 for entry in entries)
    p_values = ", ".join(f"{entry['p_value']:.3f}" for entry in entries)
    return (
        f"Paired bootstrap ({label}, {len(entries)} seeds, {{bootstrap}} resamples): "
        f"dGSSI mean {mean_delta:+.4f}, p<0.05 in {significant}/{len(entries)} seeds. "
        f"Per-seed p: {p_values}."
    )


def main():
    args = parse_args()
    from configs.datasets import get_dataset, mappings_path

    with open(mappings_path(get_dataset(args.dataset)), "r", encoding="utf8") as fr:
        symptom_norm_dict = json.load(fr)[0]

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    splits = [split.strip() for split in args.splits.split(",") if split.strip()]
    if "threshold" in args.variant_list and TUNING_SPLIT not in splits:
        print(
            f"[tune] threshold baseline: adding '{TUNING_SPLIT}' for per-seed tau tuning",
            flush=True,
        )
        splits.append(TUNING_SPLIT)
    pairs = [("nrc", "greedy")]
    if "threshold" in args.variant_list:
        pairs.append(("nrc", "threshold"))
    rng = random.Random(args.rng_seed)
    rules = args.aggregator_list
    results = {
        split: {
            rule: {variant: defaultdict(list) for variant in args.variant_list}
            for rule in rules
        }
        for split in splits
    }
    comparisons = {
        split: {
            rule: {
                f"{left}_vs_{right}": {"gssi": [], "gsi": []}
                for left, right in pairs
            }
            for rule in rules
        }
        for split in splits
    }
    tuned_taus = {rule: [] for rule in rules}

    for seed in seeds:
        seed_dir = seed_dir_for(args.run_root, seed)
        args.ner_checkpoint = os.path.join(seed_dir, "checkpoints", "ner")
        args.norm_checkpoint = os.path.join(seed_dir, "checkpoints", f"normalizer-{args.recaller}")
        args.clf_checkpoint = os.path.join(seed_dir, "checkpoints", f"status-cwl-{args.context_window}")
        if not os.path.isdir(args.ner_checkpoint):
            print(f"[skip] seed {seed}: missing checkpoints under {seed_dir}", flush=True)
            continue

        # 阶段一：加载（或构建）每个split的候选缓存，让threshold
        # 基线能先在内部验证集上调tau。
        caches = {}
        labels = {}
        for split in splits:
            raw_labels_path = os.path.join(args.experiment_dir, "raw", f"{split}.json")
            sr_labels_path = os.path.join(args.experiment_dir, "sr", f"{split}.json")
            with open(raw_labels_path, "r", encoding="utf8") as fr:
                raw_labels = json.load(fr)
            with open(sr_labels_path, "r", encoding="utf8") as fr:
                sr_labels = json.load(fr)

            cache_path = os.path.join(
                args.cache_dir,
                f"candidates_{split}_seed{int(seed):04d}_{args.model}-{args.recaller}.json",
            )
            if os.path.isfile(cache_path) and not args.rebuild_cache:
                cache_rows = load_cache(cache_path)
                print(f"[cache] seed {seed} {split}: {len(cache_rows)} turns", flush=True)
            else:
                print(f"[gpu ] seed {seed} {split}: building candidate cache ...", flush=True)
                cache_rows = build_candidate_cache(args, split, cache_path)
            caches[split] = cache_rows
            labels[split] = (raw_labels, sr_labels)

        # 阶段二：在内部验证集上按seed和聚合规则分别调tau。
        tau_by_rule = {}
        if "threshold" in args.variant_list:
            for rule in rules:
                tau_rule, tune_gssi = tune_threshold(
                    caches[TUNING_SPLIT], labels[TUNING_SPLIT][0],
                    symptom_norm_dict, args, aggregator=rule,
                )
                tau_by_rule[rule] = tau_rule
                tuned_taus[rule].append(tau_rule)
                print(
                    f"[tune] seed {seed} rule={rule}: tau={tau_rule:.2f} "
                    f"(internal-validation GSSI={tune_gssi:.4f})",
                    flush=True,
                )

        for split in splits:
            raw_labels, sr_labels = labels[split]
            # 与规则无关的解码在各聚合规则之间共享。
            decoded = {
                variant: build_result_lst(
                    variant,
                    caches[split],
                    desc=(
                        f"seed {seed:04d} {split} {variant}"
                        if variant == "nrc" else None
                    ),
                )
                for variant in args.variant_list
                if variant != "threshold"
            }
            for rule in rules:
                variant_results = {}
                for variant in args.variant_list:
                    if variant == "threshold":
                        result_lst = build_result_lst(
                            "threshold", caches[split], tau=tau_by_rule[rule],
                        )
                    else:
                        result_lst = decoded[variant]
                    output = score_result_lst(
                        variant, result_lst, rule,
                        raw_labels, sr_labels, symptom_norm_dict,
                    )
                    variant_results[variant] = output
                    for metric in ("LSSI", "GSSI", "GSI"):
                        results[split][rule][variant][metric].append(output[metric])

                for left, right in pairs:
                    key = f"{left}_vs_{right}"
                    comparisons[split][rule][key]["gssi"].append(
                        paired_bootstrap(
                            variant_results[left]["per_dialogue"],
                            variant_results[right]["per_dialogue"],
                            "gssi_f1",
                            args.bootstrap,
                            rng,
                        )
                    )
                    comparisons[split][rule][key]["gsi"].append(
                        paired_bootstrap(
                            variant_results[left]["per_dialogue"],
                            variant_results[right]["per_dialogue"],
                            "gsi_f1",
                            args.bootstrap,
                            rng,
                        )
                    )

    def summarize(values):
        if not values:
            return None
        return {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        }

    summary = {
        "config": {
            "model": args.model,
            "recaller": args.recaller,
            "context_window": args.context_window,
            "aggregator": args.aggregator,
            "aggregators": rules,
            "ner_top_k": args.ner_top_k,
            "seeds": args.seeds,
            "splits": args.splits,
            "bootstrap": args.bootstrap,
            "variants": args.variant_list,
            "threshold_grid": (
                args.threshold_values if "threshold" in args.variant_list else None
            ),
        },
        "splits": {},
    }

    for split in splits:
        summary["splits"][split] = {}
        for rule in rules:
            variant_summary = {
                variant: {
                    metric: summarize(results[split][rule][variant][metric])
                    for metric in ("LSSI", "GSSI", "GSI")
                }
                for variant in args.variant_list
            }
            summary["splits"][split][rule] = {
                "variants": variant_summary,
                "comparisons": comparisons[split][rule],
            }

    if "threshold" in args.variant_list:
        summary["threshold_baseline"] = {
            "tuning_split": TUNING_SPLIT,
            "taus_per_seed_by_rule": tuned_taus,
        }

    report_json = os.path.join(args.out_dir, "ablation_report.json")
    with open(report_json, "w", encoding="utf8") as fw:
        json.dump(summary, fw, ensure_ascii=False, indent=2)

    lines = ["# NRC decoder ablation: NRC vs greedy vs tuned threshold", ""]
    for split in splits:
        lines += [f"## Split: {split}", ""]
        for rule in rules:
            split_summary = summary["splits"][split][rule]
            lines += [
                f"### Aggregator: {rule}",
                "",
                "| variant | LSSI | GSSI | GSI | dGSSI vs greedy |",
                "|---|---|---|---|---|",
            ]
            greedy_row = split_summary["variants"]["greedy"]
            for variant in args.variant_list:
                row = split_summary["variants"][variant]
                delta = ""
                if variant != "greedy" and row["GSSI"] and greedy_row["GSSI"]:
                    delta = f"{row['GSSI']['mean'] - greedy_row['GSSI']['mean']:+.4f}"
                lines.append(
                    f"| {variant} | {_format_metric(row['LSSI'])} | "
                    f"{_format_metric(row['GSSI'])} | {_format_metric(row['GSI'])} | {delta} |"
                )

            for left, right in pairs:
                pair_key = f"{left}_vs_{right}"
                gssi_text = _format_bootstrap(
                    f"{left} vs {right}",
                    split_summary["comparisons"][pair_key]["gssi"],
                )
                if gssi_text:
                    lines.extend(["", gssi_text.format(bootstrap=args.bootstrap)])
                gsi_entries = [
                    entry
                    for entry in split_summary["comparisons"][pair_key]["gsi"]
                    if entry
                ]
                if gsi_entries:
                    significant = sum(entry["p_value"] < 0.05 for entry in gsi_entries)
                    lines.append(
                        f"dGSI p<0.05 in {significant}/{len(gsi_entries)} seeds."
                    )
            if "threshold" in args.variant_list and tuned_taus[rule]:
                taus_text = ", ".join(f"{tau:.2f}" for tau in tuned_taus[rule])
                lines.append(
                    f"Threshold baseline: per-seed tau tuned on {TUNING_SPLIT} "
                    f"by GSSI ({rule}): {taus_text}."
                )
            lines.append("")

    report_md = os.path.join(args.out_dir, "ablation_report.md")
    with open(report_md, "w", encoding="utf8") as fw:
        fw.write("\n".join(lines) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Ablation report: {report_md}\nFull JSON: {report_json}")


if __name__ == "__main__":
    main()
