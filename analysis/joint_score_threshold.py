#!/usr/bin/env python
"""在NRC联合得分上调阈值（零训练基线）。

null拒绝解码器保留span当且仅当r*s*p > max(1 - r, EPS)，即在得分族的
固定点theta = 1上运行

    S_i = r_i * s_i * p_i / max(1 - r_i, EPS)      (当且仅当S_i > theta时保留span)

其中r/s/p分别是该span最强候选的NER置信度、标准化置信度和argmax
状态后验。本脚本在与span置信度过滤基线相同的协议下（固定网格、取GSSI
最优、并列时取最大theta）在内部验证集上扫描theta，然后报告所选theta
及theta = 1（NRC工作点，必须复现解码器的数值）下的官方开发集GSSI。

只消费缓存的推理输出，无需运行模型。split标签从原始IMCS-V2文件确定性
重建，并与每个缓存中的dialogue id核对。

用法:
    python analysis/joint_score_threshold.py
    python analysis/joint_score_threshold.py --seeds 42 --no-plot
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.experiment import (
    deduplicate_train_against_dev,
    select_dialogue_limit,
    select_train_fraction,
    split_dialogues,
)
from utils.metrics import aggregate_predictions, evaluate_global
from utils.tqdm_log import tqdm_log

EPS = 1e-8
DEFAULT_GRID = (
    "0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,"
    "0.8,0.85,0.9,0.95,1.0,1.25,1.5,2.0,3.0,5.0"
)
KNOWN_RULES = ("max_confidence", "latest_mention", "majority_vote", "mean_probability")


def parse_args():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(
        description="Tune a threshold on the NRC joint score from cached candidates."
    )
    parser.add_argument(
        "--run-root",
        default=os.path.join(repo_root, "runs", "experiment-imcs-v2"),
        help="NRC run directory to read cached candidates from "
             "(point it at the run directory produced by scripts/run_pipeline.sh)",
    )
    parser.add_argument(
        "--cache-dir", default=None,
        help="candidate cache directory; defaults to <run-root>/ablation/cache",
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="output directory; defaults to <run-root>/ablation/joint-score-tuning",
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="directory holding IMCS-V2_{train,dev}.json; defaults to DATA_DIR",
    )
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--model", choices=["bert", "medbert", "ehealth"], default="ehealth")
    parser.add_argument("--recaller", choices=["bge", "bm25"], default="bge")
    parser.add_argument("--aggregator", choices=KNOWN_RULES, default="max_confidence")
    parser.add_argument(
        "--aggregators", default=None,
        help="comma list of rules to scan (subset of max_confidence,"
             "latest_mention,majority_vote,mean_probability)",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--official-dialogue-limit", type=int, default=0)
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--replot", action="store_true",
        help="skip the sweep and regenerate plots from the saved report JSON",
    )
    return parser.parse_args()


def rebuild_split_labels(args):
    """重建internal_val和official_dev的原始标签字典。"""
    from configs.model_config import DATA_DIR

    dataset_dir = args.dataset_dir or DATA_DIR
    with open(os.path.join(dataset_dir, "raw", "IMCS-V2_train.json"), encoding="utf8") as fh:
        raw_train = json.load(fh)
    with open(os.path.join(dataset_dir, "raw", "IMCS-V2_dev.json"), encoding="utf8") as fh:
        raw_dev = json.load(fh)

    official_dev, _ = select_dialogue_limit(
        raw_dev, args.official_dialogue_limit, args.split_seed
    )
    deduplicated, _ = deduplicate_train_against_dev(raw_train, raw_dev)
    selected = select_train_fraction(deduplicated, args.train_fraction, args.split_seed)
    _, internal_val, _ = split_dialogues(
        selected, args.validation_fraction, args.split_seed
    )
    return {"internal_val": internal_val, "official_dev": official_dev}


def verify_cache_ids(labels, cache_rows, split, seed):
    label_ids = {str(key) for key in labels}
    cache_ids = {str(item["id"]) for item in cache_rows}
    if label_ids != cache_ids:
        missing = sorted(label_ids - cache_ids)[:5]
        extra = sorted(cache_ids - label_ids)[:5]
        raise SystemExit(
            f"[verify] seed {seed} {split}: rebuilt labels do not match cache ids "
            f"({len(label_ids)} labels vs {len(cache_ids)} cache dialogues); "
            f"missing={missing} extra={extra}. Check --split-seed/--validation-fraction."
        )


def load_cache_path(cache_dir, split, seed, model, recaller):
    path = os.path.join(
        cache_dir, f"candidates_{split}_seed{int(seed):04d}_{model}-{recaller}.json"
    )
    if not os.path.isfile(path):
        raise SystemExit(f"[missing] candidate cache not found: {path}")
    with open(path, encoding="utf8") as fh:
        return json.load(fh)


def joint_score(mention):
    """返回NRC联合得分的分子与分母，无法计算时返回None。

    与pipeline.nrc._best_candidate保持一致：最高norm得分、argmax状态。
    """
    candidates = mention.get("candidates") or []
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: float(candidate.get("norm_score", 0.0)))
    probabilities = [float(value) for value in best.get("status_probs", [])]
    if len(probabilities) != 3:
        return None
    status = max(range(len(probabilities)), key=lambda index: probabilities[index])
    numerator = (
        float(mention.get("ner_score", 0.5))
        * float(best.get("norm_score", 1.0 / 3.0))
        * probabilities[status]
    )
    denominator = max(1.0 - float(mention.get("ner_score", 0.5)), EPS)
    return numerator, denominator


def joint_threshold_turn(item, theta):
    """仅对联合得分超过theta的span做贪心解码。"""
    norm, clf, prob, probs = [], [], [], []
    for mention in item.get("mentions", []):
        scores = joint_score(mention)
        if scores is None:
            continue
        numerator, denominator = scores
        if numerator <= theta * denominator:
            continue
        candidates = mention["candidates"]
        selected = max(candidates, key=lambda candidate: candidate["norm_score"])
        candidate_probs = [float(value) for value in selected["status_probs"]]
        status = max(range(len(candidate_probs)), key=lambda index: candidate_probs[index])
        norm.append(selected["norm"])
        clf.append(int(status))
        prob.append(candidate_probs[status])
        probs.append(candidate_probs)
    return {
        "id": item["id"],
        "sentence_id": item.get("sentence_id", -1),
        "sentence": item.get("sentence", ""),
        "norm": norm,
        "clf": clf,
        "prob": prob,
        "probs": probs,
    }


def score_gssi(cache_rows, raw_labels, norm_dict, theta, aggregator):
    result_lst = [joint_threshold_turn(item, theta) for item in cache_rows]
    global_pred = aggregate_predictions(
        result_lst, threshold=0.5, strategy=aggregator
    )
    scores = evaluate_global(
        global_pred, raw_labels, norm_dict, skip_empty_gold=True
    )
    return scores["symptom_status"]["f1"]


def sweep_theta(cache_rows, raw_labels, norm_dict, grid, aggregator, seed):
    scan = []
    for theta in grid:
        gssi = score_gssi(cache_rows, raw_labels, norm_dict, theta, aggregator)
        print(f"    theta={theta:g}: internal-validation GSSI={gssi:.4f}", flush=True)
        scan.append((theta, gssi))
    best_theta, best_gssi = max(scan, key=lambda pair: (pair[1], pair[0]))
    print(
        f"    [selected] theta={best_theta:g} "
        f"(internal-validation GSSI={best_gssi:.4f})",
        flush=True,
    )
    return scan, best_theta, best_gssi


def mean_std(values):
    mean = sum(values) / len(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "std": std, "n": len(values)}


def plot_two_panel(rule, per_seed, nrc_means, out_path):
    """诊断图：内部验证与官方开发集的theta曲线。

    两幅子图形式相同：逐seed在theta网格上的GSSI曲线，标出所选
    theta*；虚线为theta = 1（NRC工作点）的五seed平均GSSI。
    """
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
    })
    fig, (ax_int, ax_off) = plt.subplots(1, 2, figsize=(7.0, 2.7), dpi=300)
    colors = plt.get_cmap("tab10").colors

    for i, (seed, payload) in enumerate(sorted(per_seed.items(), key=lambda kv: int(kv[0]))):
        color = colors[i % 10]
        theta_star = float(payload["selected_theta"])
        for ax, curve_key, at_selected in (
            (ax_int, "curve", payload["internal_gssi_at_selected"]),
            (ax_off, "official_curve", payload["official_gssi_at_selected"]),
        ):
            pts = sorted((float(t), float(g)) for t, g in payload[curve_key])
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=color, lw=1.0, alpha=0.85, label=f"seed {seed}")
            ax.plot([theta_star], [float(at_selected)], marker="o", ms=4.5,
                    mfc=color, mec="black", mew=0.5, ls="none", zorder=5)
    ax_int.axhline(nrc_means["internal"], color="0.35", ls="--", lw=0.9,
                   label="NRC ($\\theta$=1, mean)")
    ax_off.axhline(nrc_means["official"], color="0.35", ls="--", lw=0.9)
    for ax in (ax_int, ax_off):
        ax.set_xscale("log")
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0"])
        ax.set_xlabel(r"Joint-score threshold $\theta$")
        ax.tick_params(length=2.5, width=0.6)
    ax_int.set_ylabel("Internal-validation GSSI")
    ax_off.set_ylabel("Official-development GSSI")
    ax_int.legend(fontsize=6.5, ncol=2, loc="lower left", frameon=False,
                  handlelength=1.4, columnspacing=0.9)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path}")


def main():
    args = parse_args()
    from configs.model_config import DATA_DIR

    with open(os.path.join(DATA_DIR, "raw", "mappings.json"), encoding="utf8") as fh:
        norm_dict = json.load(fh)[0]

    cache_dir = args.cache_dir or os.path.join(args.run_root, "ablation", "cache")
    out_dir = args.out_dir or os.path.join(
        args.run_root, "ablation", "joint-score-tuning"
    )
    os.makedirs(out_dir, exist_ok=True)

    if args.replot:
        report_path = os.path.join(out_dir, "joint_score_tuning_report.json")
        with open(report_path, encoding="utf8") as fh:
            report = json.load(fh)
        for rule, summary in report["rules"].items():
            per_seed = summary["per_seed"]
            nrc_means = {
                "internal": summary["internal_gssi_at_nrc"]["mean"],
                "official": summary["official_gssi_at_nrc"]["mean"],
            }
            if not args.no_plot:
                plot_two_panel(
                    rule, per_seed, nrc_means,
                    os.path.join(out_dir, f"joint_score_tuning_{rule}.png"),
                )
        return

    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    rules = [
        rule.strip() for rule in (args.aggregators or "").split(",") if rule.strip()
    ] or [args.aggregator]
    unknown = [rule for rule in rules if rule not in KNOWN_RULES]
    if unknown:
        raise SystemExit(f"Unknown aggregators: {unknown}; choose from {KNOWN_RULES}")
    grid = [float(value) for value in args.grid.split(",") if value.strip()]
    if not any(abs(theta - 1.0) < 1e-9 for theta in grid):
        grid.append(1.0)
        grid.sort()
        print("[grid] theta=1.0 (NRC operating point) added to the scan grid")

    labels = rebuild_split_labels(args)
    report = {
        "config": {
            "run_root": args.run_root,
            "cache_dir": cache_dir,
            "seeds": seeds,
            "model": args.model,
            "recaller": args.recaller,
            "rules": rules,
            "grid": grid,
            "split_seed": args.split_seed,
            "validation_fraction": args.validation_fraction,
            "train_fraction": args.train_fraction,
            "official_dialogue_limit": args.official_dialogue_limit,
        },
        "rules": {},
    }

    for rule in rules:
        print(f"===== rule = {rule} =====", flush=True)
        per_seed = {}
        for seed in seeds:
            caches = {
                split: load_cache_path(cache_dir, split, seed, args.model, args.recaller)
                for split in ("internal_val", "official_dev")
            }
            for split, rows in caches.items():
                verify_cache_ids(labels[split], rows, split, seed)

            print(f"[seed {seed}] scanning theta on internal validation ...", flush=True)
            scan, best_theta, _ = sweep_theta(
                caches["internal_val"], labels["internal_val"], norm_dict,
                grid, rule, seed,
            )
            print(f"[seed {seed}] scanning theta on official development ...", flush=True)
            official_scan = []
            for theta in grid:
                gssi = score_gssi(
                    caches["official_dev"], labels["official_dev"], norm_dict,
                    theta, rule,
                )
                print(
                    f"    theta={theta:g}: official-development GSSI={gssi:.4f}",
                    flush=True,
                )
                official_scan.append((theta, gssi))
            official_map = dict(official_scan)
            gssi_selected = official_map[best_theta]
            gssi_nrc = official_map[1.0]
            gssi_nrc_internal = dict(scan)[1.0]
            per_seed[str(seed)] = {
                "curve": scan,
                "official_curve": official_scan,
                "selected_theta": best_theta,
                "internal_gssi_at_selected": dict(scan)[best_theta],
                "internal_gssi_at_nrc": gssi_nrc_internal,
                "official_gssi_at_selected": gssi_selected,
                "official_gssi_at_nrc": gssi_nrc,
            }
            print(
                f"[seed {seed}] rule={rule}: theta*={best_theta:g} | "
                f"official GSSI {gssi_selected:.4f} (tuned) vs "
                f"{gssi_nrc:.4f} (NRC, theta=1) | delta {gssi_selected - gssi_nrc:+.4f}",
                flush=True,
            )

        nrc_means = {
            "internal": mean_std(
                [payload["internal_gssi_at_nrc"] for payload in per_seed.values()]
            )["mean"],
            "official": mean_std(
                [payload["official_gssi_at_nrc"] for payload in per_seed.values()]
            )["mean"],
        }
        summary = {
            "per_seed": per_seed,
            "selected_thetas": [payload["selected_theta"] for payload in per_seed.values()],
            "official_gssi_at_selected": mean_std(
                [payload["official_gssi_at_selected"] for payload in per_seed.values()]
            ),
            "official_gssi_at_nrc": mean_std(
                [payload["official_gssi_at_nrc"] for payload in per_seed.values()]
            ),
            "internal_gssi_at_nrc": mean_std(
                [payload["internal_gssi_at_nrc"] for payload in per_seed.values()]
            ),
        }
        tuned, nrc = summary["official_gssi_at_selected"], summary["official_gssi_at_nrc"]
        print(
            f"[summary] rule={rule}: official GSSI over {len(seeds)} seeds | "
            f"tuned joint-score filter {tuned['mean']:.4f}±{tuned['std']:.4f} vs "
            f"NRC (theta=1) {nrc['mean']:.4f}±{nrc['std']:.4f} | "
            f"delta {tuned['mean'] - nrc['mean']:+.4f}",
            flush=True,
        )
        report["rules"][rule] = summary

        if not args.no_plot:
            plot_two_panel(
                rule, per_seed, nrc_means,
                os.path.join(out_dir, f"joint_score_tuning_{rule}.png"),
            )

    report_path = os.path.join(out_dir, "joint_score_tuning_report.json")
    with open(report_path, "w", encoding="utf8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
