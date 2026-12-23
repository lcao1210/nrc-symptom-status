"""IMCS-V2上的过滤基线对比分析（在仓库根目录运行）：

    python analysis/filter_comparison.py

先从原始JSON重建split标签，再逐seed只使用decoder消融运行的冻结
候选缓存（ablation/cache/，由experiments/run_nrc_ablation.py生成），把
调优后的span置信度 / 联合得分 / margin过滤器与greedy、NRC在
tau = 0.5和tau = 0下对比，并收集greedy到NRC的对话级转变统计与
数据集统计。用NRC_RUN_DIR指向运行目录（默认runs/experiment-imcs-v2）。
输出：本脚本同目录下的filter_comparison.json。
"""
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = Path(os.environ.get("NRC_RUN_DIR", REPO / "runs" / "experiment-imcs-v2"))
CACHE = RUN / "ablation" / "cache"
DATASETS = REPO / "datasets"
OUT = HERE / "filter_comparison.json"
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(HERE))

from experiments import run_nrc_ablation as ablation  # noqa: E402
from joint_score_threshold import rebuild_split_labels  # noqa: E402
from utils.metrics import aggregate_predictions, evaluate_global  # noqa: E402


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def summarize(values):
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "per_seed": values,
    }


def dataset_stats(path):
    data = read_json(path)
    n_dialogues = len(data)
    n_mentions = 0
    n_unique_gold = 0
    term_dialogue_pairs = 0
    conflicting_pairs = 0
    for case in data.values():
        n_unique_gold += len(case["implicit_info"]["Symptom"])
        mention_statuses = defaultdict(set)
        for turn in case["dialogue"]:
            norms = turn.get("symptom_norm", [])
            statuses = turn.get("symptom_type", [])
            if len(norms) != len(statuses):
                raise ValueError("symptom_norm and symptom_type lengths differ")
            n_mentions += len(norms)
            for norm, status in zip(norms, statuses):
                mention_statuses[norm].add(str(status))
        term_dialogue_pairs += len(mention_statuses)
        conflicting_pairs += sum(len(statuses) > 1 for statuses in mention_statuses.values())
    diagnoses = sorted({case.get("diagnosis", "") for case in data.values()})
    return {
        "dialogues": n_dialogues,
        "symptom_mentions": n_mentions,
        "mentions_per_dialogue": n_mentions / n_dialogues,
        "unique_gold_symptoms": n_unique_gold,
        "unique_gold_symptoms_per_dialogue": n_unique_gold / n_dialogues,
        "symptom_dialogue_pairs_with_mentions": term_dialogue_pairs,
        "conflicting_symptom_dialogue_pairs": conflicting_pairs,
        "conflicting_share": conflicting_pairs / term_dialogue_pairs,
        "diagnoses": diagnoses,
    }


def cache_for(seed, split):
    path = CACHE / f"candidates_{split}_seed{seed:04d}_ehealth-bge.json"
    return read_json(path)


def norm_dict():
    return read_json(DATASETS / "raw" / "mappings.json")[0]


def labels_by_split():
    args = SimpleNamespace(
        dataset_dir=str(DATASETS),
        official_dialogue_limit=0,
        split_seed=42,
        train_fraction=1.0,
        validation_fraction=0.15,
    )
    return rebuild_split_labels(args)


def score_predictions(predictions, labels, norms, threshold):
    global_pred = aggregate_predictions(
        predictions, threshold=threshold, strategy="max_confidence"
    )
    return evaluate_global(global_pred, labels, norms), global_pred


def best_candidate(mention):
    candidates = mention.get("candidates") or []
    if not candidates:
        return None
    best = max(candidates, key=lambda item: float(item.get("norm_score", 0.0)))
    probs = [float(value) for value in best.get("status_probs", [])]
    if len(probs) != 3:
        return None
    return best, max(probs)


def margin_value(mention):
    selected = best_candidate(mention)
    if selected is None:
        return None
    best, p = selected
    r = float(mention.get("ner_score", 0.5))
    numerator = r * float(best.get("norm_score", 1.0 / 3.0)) * p
    return numerator / max(1.0 - r, 1e-8)


def pi_value(mention):
    selected = best_candidate(mention)
    if selected is None:
        return None
    best, p = selected
    return (
        float(mention.get("ner_score", 0.5))
        * float(best.get("norm_score", 1.0 / 3.0))
        * p
    )


def filtered_predictions(cache, threshold, scorer):
    output = []
    for row in cache:
        mentions = [
            mention for mention in row.get("mentions", [])
            if (value := scorer(mention)) is not None and value > threshold
        ]
        output.append(ablation.greedy_turn({**row, "mentions": mentions}))
    return output


def tune_filter(cache, labels, norms, scorer, grid):
    scores = []
    for threshold in grid:
        predictions = filtered_predictions(cache, threshold, scorer)
        result, _ = score_predictions(predictions, labels, norms, threshold=0.5)
        scores.append((threshold, result["symptom_status"]["f1"]))
    return max(scores, key=lambda pair: (pair[1], pair[0]))


def dialogue_transition(greedy, nrc, gold):
    gs, ns = set(greedy), set(nrc)
    g_pairs = {(key, str(value)) for key, value in greedy.items()}
    n_pairs = {(key, str(value)) for key, value in nrc.items()}
    gold_pairs = {(key, str(value)) for key, value in gold.items()}
    gold_terms = set(gold)
    removed = gs - ns
    shared_flips = {
        key for key in gs & ns if str(greedy[key]) != str(nrc[key])
    }
    gold_status_flips = shared_flips & gold_terms
    status_error_transitions = {
        "wrong_status_pairs_removed": 0,
        "wrong_status_pairs_corrected": 0,
        "wrong_status_pairs_retained_unchanged": 0,
        "wrong_status_pairs_changed_but_still_wrong": 0,
        "wrong_status_pairs_introduced": 0,
    }
    for key in gold_terms:
        expected = str(gold[key])
        old = str(greedy[key]) if key in greedy else None
        new = str(nrc[key]) if key in nrc else None
        if old is not None and old != expected:
            if new is None:
                status_error_transitions["wrong_status_pairs_removed"] += 1
            elif new == expected:
                status_error_transitions["wrong_status_pairs_corrected"] += 1
            elif new == old:
                status_error_transitions["wrong_status_pairs_retained_unchanged"] += 1
            else:
                status_error_transitions["wrong_status_pairs_changed_but_still_wrong"] += 1
        elif old == expected and new is not None and new != expected:
            status_error_transitions["wrong_status_pairs_introduced"] += 1
    result = {
        "terms_removed": len(removed),
        "spurious_terms_removed": sum(key not in gold_terms for key in removed),
        "gold_terms_removed": sum(key in gold_terms for key in removed),
        "shared_status_flips": len(shared_flips),
        "gold_symptom_status_flips": len(gold_status_flips),
        "status_flips_corrected": sum(
            str(greedy[key]) != str(gold[key]) and str(nrc[key]) == str(gold[key])
            for key in gold_status_flips
        ),
        "status_flips_introduced": sum(
            str(greedy[key]) == str(gold[key]) and str(nrc[key]) != str(gold[key])
            for key in gold_status_flips
        ),
        "greedy_correct_pairs_removed": len((g_pairs & gold_pairs) - n_pairs),
        "nrc_correct_pairs_added": len((n_pairs & gold_pairs) - g_pairs),
        "greedy_false_pairs_removed": len((g_pairs - gold_pairs) - n_pairs),
        "nrc_false_pairs_remaining": len(n_pairs - gold_pairs),
        "greedy_spurious_terms": sum(key not in gold_terms for key in gs),
        "nrc_spurious_terms": sum(key not in gold_terms for key in ns),
        "greedy_status_mismatch_terms": sum(
            key in gold_terms and str(greedy[key]) != str(gold[key]) for key in gs
        ),
        "nrc_status_mismatch_terms": sum(
            key in gold_terms and str(nrc[key]) != str(gold[key]) for key in ns
        ),
        **status_error_transitions,
    }
    return result


def average_dict(rows):
    keys = rows[0]
    return {key: statistics.fmean(row[key] for row in rows) for key in keys}


def find_real_rejected_example(cache):
    candidates = []
    for row in cache:
        for mention in row.get("mentions", []):
            selected = best_candidate(mention)
            if selected is None:
                continue
            best, p = selected
            r = float(mention.get("ner_score", 0.5))
            s = float(best.get("norm_score", 1.0 / 3.0))
            pi = r * s * p
            null = 1.0 - r
            if r >= 0.9 and pi <= null:
                candidates.append({
                    "dialogue_id": str(row["id"]),
                    "sentence_id": str(row["sentence_id"]),
                    "entity": mention.get("entity", ""),
                    "normalization": best.get("norm", ""),
                    "status": best.get("status"),
                    "r": r,
                    "s": s,
                    "p": p,
                    "pi": pi,
                    "null": null,
                })
    return sorted(candidates, key=lambda item: (item["r"], item["null"] - item["pi"]), reverse=True)[:20]


def main():
    norms = norm_dict()
    labels = labels_by_split()
    grid = [round(value / 100, 2) for value in range(5, 100, 5)]
    output = {
        "dataset_statistics": {
            "train": dataset_stats(DATASETS / "raw" / "IMCS-V2_train.json"),
            "official_dev": dataset_stats(DATASETS / "raw" / "IMCS-V2_dev.json"),
        },
        "threshold_grid": grid,
        "per_seed": {},
    }
    main_scores = defaultdict(list)
    no_tau_scores = defaultdict(list)
    pi_threshold_scores = []
    margin_threshold_scores = []
    transition_rows = []

    for seed in (42, 43, 44, 45, 46):
        val_cache = cache_for(seed, "internal_val")
        dev_cache = cache_for(seed, "official_dev")
        val_labels = labels["internal_val"]
        dev_labels = labels["official_dev"]
        pi_threshold, pi_val = tune_filter(val_cache, val_labels, norms, pi_value, grid)
        margin_threshold, margin_val = tune_filter(val_cache, val_labels, norms, margin_value, grid)
        r_threshold, r_val = tune_filter(
            val_cache, val_labels, norms,
            lambda mention: float(mention.get("ner_score", 0.5)), grid,
        )

        greedy_rows = [ablation.greedy_turn(row) for row in dev_cache]
        nrc_rows = ablation.decode_nrc_rows(dev_cache)
        greedy_metrics, greedy_pred = score_predictions(greedy_rows, dev_labels, norms, 0.5)
        nrc_metrics, nrc_pred = score_predictions(nrc_rows, dev_labels, norms, 0.5)
        greedy_no_tau_metrics, _ = score_predictions(greedy_rows, dev_labels, norms, 0.0)
        nrc_no_tau_metrics, _ = score_predictions(nrc_rows, dev_labels, norms, 0.0)
        pi_rows = filtered_predictions(dev_cache, pi_threshold, pi_value)
        margin_rows = filtered_predictions(dev_cache, margin_threshold, margin_value)
        r_rows = filtered_predictions(dev_cache, r_threshold, lambda mention: float(mention.get("ner_score", 0.5)))
        pi_metrics, _ = score_predictions(pi_rows, dev_labels, norms, 0.5)
        margin_metrics, _ = score_predictions(margin_rows, dev_labels, norms, 0.5)
        r_metrics, _ = score_predictions(r_rows, dev_labels, norms, 0.5)

        for variant, metric in (
            ("greedy_tau_0.5", greedy_metrics), ("nrc_tau_0.5", nrc_metrics),
            ("pi_filter_tau_0.5", pi_metrics), ("margin_filter_tau_0.5", margin_metrics),
            ("span_filter_tau_0.5", r_metrics),
        ):
            for endpoint in ("symptom_status", "symptom_only"):
                for key in ("precision", "recall", "f1"):
                    main_scores[f"{variant}.{endpoint}.{key}"].append(metric[endpoint][key])
        for variant, metric in (("greedy_no_tau", greedy_no_tau_metrics), ("nrc_no_tau", nrc_no_tau_metrics)):
            for endpoint in ("symptom_status", "symptom_only"):
                for key in ("precision", "recall", "f1"):
                    no_tau_scores[f"{variant}.{endpoint}.{key}"].append(metric[endpoint][key])

        raw_dev = dev_labels
        per_dialogue = []
        for dialogue_id, gold_case in raw_dev.items():
            key = str(dialogue_id)
            per_dialogue.append(dialogue_transition(
                greedy_pred.get(key, {}), nrc_pred.get(key, {}),
                gold_case["implicit_info"]["Symptom"],
            ))
        transition_rows.extend(per_dialogue)
        output["per_seed"][str(seed)] = {
            "selected_thresholds": {
                "span_confidence_theta": r_threshold,
                "joint_score_pi_theta": pi_threshold,
                "margin_ratio_exp_delta": margin_threshold,
                "margin_delta": math.log(margin_threshold),
            },
            "internal_validation_gssi": {
                "span_filter": r_val,
                "pi_filter": pi_val,
                "margin_filter": margin_val,
            },
            "official_dev": {
                "greedy_tau_0.5": greedy_metrics,
                "nrc_tau_0.5": nrc_metrics,
                "span_filter_tau_0.5": r_metrics,
                "pi_filter_tau_0.5": pi_metrics,
                "margin_filter_tau_0.5": margin_metrics,
                "greedy_no_tau": greedy_no_tau_metrics,
                "nrc_no_tau": nrc_no_tau_metrics,
            },
            "dialogue_transition_totals": average_dict(per_dialogue) if per_dialogue else {},
        }
        pi_threshold_scores.append(pi_metrics["symptom_status"]["f1"])
        margin_threshold_scores.append(margin_metrics["symptom_status"]["f1"])

    output["summary"] = {key: summarize(values) for key, values in main_scores.items()}
    output["no_tau_summary"] = {key: summarize(values) for key, values in no_tau_scores.items()}
    output["transition_per_dialogue_seed_mean"] = average_dict(transition_rows)
    output["real_high_confidence_rejected_examples_seed42"] = find_real_rejected_example(
        cache_for(42, "official_dev")
    )
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
