#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CMDD后续实验：调优的联合得分 / margin过滤器与tau=0消融。

第二语料上的实验1：逐seed在CMDD内部验证划分上调优联合得分过滤器
（保留span当且仅当pi = r*s*p > eta）和margin过滤器（保留span当且
仅当pi / max(1-r, EPS) > theta，以delta = log theta报告），以
max-confidence聚合下的内部验证GSSI为准，在固定网格
{0.05, 0.10, ..., 0.95} 上扫描、并列时取更大的截断值，再用选定的过滤器
在官方dev上评分。

第二语料上的实验2：以tau = 0的聚合后发射门限重新聚合缓存的
greedy和NRC行。

协议与filter_comparison.py完全一致（严格 > 保留规则、同一网格、同样的
选择并列规则、max_confidence聚合）。只消费缓存的推理输出；NRC解码器
本身来自pipeline/nrc.py，规则不会与方法脱节。

前置条件：decoder消融生成的CMDD候选缓存，例如

    python -m data.experiment --dataset cmdd
    python -m experiments.run_nrc_ablation --dataset cmdd \
        --experiment-dir datasets/experiment-cmdd --run-root runs/cmdd \
        --splits internal_val,official_dev --variants greedy,nrc
    CMDD_RUN_DIR=runs/cmdd python analysis/cmdd_filter_comparison.py

将CMDD_RUN_DIR指向该运行目录（默认runs/experiment-cmdd）。split标签
按datasets/experiment-cmdd-example/manifest.json中的角色映射，直接从
datasets/raw_cmdd读取（internal_val = 官方dev，official_dev = 官方
test）。输出：本脚本同目录下的filters_tau0_report.json。
"""
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from experiments.run_nrc_ablation import decode_nrc_rows  # noqa: E402

RUN = Path(os.environ.get("CMDD_RUN_DIR", REPO / "runs" / "experiment-cmdd"))
MAPPINGS = REPO / "datasets" / "raw_cmdd" / "mappings.json"
SEEDS = (42, 43, 44, 45, 46)
GRID = [round(v / 100, 2) for v in range(5, 100, 5)]
EPS = 1e-8
RULES = ("max_confidence", "latest_mention", "majority_vote", "mean_probability")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _set_scores(prediction, label):
    prediction, label = set(prediction), set(label)
    correct = len(prediction & label)
    precision = correct / len(prediction) if prediction else (1.0 if not label else 0.0)
    recall = correct / len(label) if label else (1.0 if not prediction else 0.0)
    f1 = 2 * correct / (len(prediction) + len(label)) if prediction or label else 1.0
    return precision, recall, f1


def compute_prf(preds, labels, skip_empty_gold=True):
    scores = []
    for pred, label in zip(preds, labels):
        if skip_empty_gold and not label:
            continue
        scores.append(_set_scores(pred, label))
    if not scores:
        return 0.0, 0.0, 0.0
    n = len(scores)
    return (
        sum(s[0] for s in scores) / n,
        sum(s[1] for s in scores) / n,
        sum(s[2] for s in scores) / n,
    )


def aggregate_predictions(result_lst, threshold=0.5, strategy="max_confidence"):
    grouped = defaultdict(lambda: defaultdict(list))
    for result in result_lst:
        for index, (norm, label, confidence) in enumerate(zip(
            result.get("norm", []), result.get("clf", []), result.get("prob", [])
        )):
            probabilities = result["probs"][index]
            grouped[result["id"]][norm].append({
                "label": int(label),
                "confidence": float(confidence),
                "probs": [float(v) for v in probabilities],
                "sentence_id": int(result.get("sentence_id", -1)),
            })
    output = {}
    for dialogue_id, symptoms in grouped.items():
        output[dialogue_id] = {}
        for symptom, mentions in symptoms.items():
            if strategy == "max_confidence":
                selected = max(mentions, key=lambda item: (item["confidence"], item["sentence_id"]))
                label, confidence = selected["label"], selected["confidence"]
            elif strategy == "latest_mention":
                selected = max(mentions, key=lambda item: item["sentence_id"])
                label, confidence = selected["label"], selected["confidence"]
            else:
                mean_probs = [sum(m["probs"][c] for m in mentions) / len(mentions) for c in range(3)]
                if strategy == "majority_vote":
                    votes = [sum(m["label"] == c for m in mentions) for c in range(3)]
                    label = max(range(3), key=lambda c: (votes[c], mean_probs[c], -c))
                else:
                    label = max(range(3), key=lambda c: (mean_probs[c], -c))
                confidence = mean_probs[label]
            if confidence > threshold:
                output[dialogue_id][symptom] = str(label)
    return output


def evaluate_global(result_dict, label_dict, symptom_norm_dict, skip_empty_gold=True):
    label_symid_dict, label_sym_dict = {}, {}
    for dial_id, content in label_dict.items():
        label = content["implicit_info"]["Symptom"]
        label_sym_dict[dial_id] = list(label.keys())
        label_symid_dict[dial_id] = [symptom_norm_dict[sym] * 3 + int(res) for sym, res in label.items()]
    pred_symid_dict, pred_sym_dict = {}, {}
    for dial_id, pred in result_dict.items():
        pred_sym_dict[dial_id] = list(pred.keys())
        pred_symid_dict[dial_id] = [symptom_norm_dict[sym] * 3 + int(res) for sym, res in pred.items() if sym in symptom_norm_dict]
    label_symid_lst = [label_symid_dict.get(did, []) for did in label_symid_dict]
    pred_symid_lst = [pred_symid_dict.get(did, []) for did in label_symid_dict]
    p1, r1, f1 = compute_prf(pred_symid_lst, label_symid_lst, skip_empty_gold=skip_empty_gold)
    label_sym_lst = [label_sym_dict.get(did, []) for did in label_sym_dict]
    pred_sym_lst = [pred_sym_dict.get(did, []) for did in label_sym_dict]
    p2, r2, f2 = compute_prf(pred_sym_lst, label_sym_lst, skip_empty_gold=skip_empty_gold)
    return {
        "symptom_status": {"precision": p1, "recall": r1, "f1": f1},
        "symptom_only": {"precision": p2, "recall": r2, "f1": f2},
    }


def greedy_turn(item):
    norm, clf, prob, probs = [], [], [], []
    for mention in item.get("mentions", []):
        candidates = mention.get("candidates") or []
        if not candidates:
            continue
        selected = max(candidates, key=lambda candidate: candidate["norm_score"])
        norm.append(selected["norm"])
        clf.append(int(selected["status"]))
        prob.append(float(selected["status_prob"]))
        probs.append([float(v) for v in selected["status_probs"]])
    return {
        "id": item["id"],
        "sentence_id": item.get("sentence_id", -1),
        "sentence": item.get("sentence", ""),
        "norm": norm, "clf": clf, "prob": prob, "probs": probs,
    }


def best_candidate(mention):
    candidates = mention.get("candidates") or []
    if not candidates:
        return None
    best = max(candidates, key=lambda c: float(c.get("norm_score", 0.0)))
    probs = [float(v) for v in best.get("status_probs", [])]
    if len(probs) != 3:
        return None
    return best, max(range(3), key=lambda i: probs[i]), probs


def pi_value(mention):
    sel = best_candidate(mention)
    if sel is None:
        return None
    best, status, probs = sel
    return float(mention.get("ner_score", 0.5)) * float(best.get("norm_score", 1.0 / 3.0)) * probs[status]


def margin_value(mention):
    sel = best_candidate(mention)
    if sel is None:
        return None
    best, status, probs = sel
    r = float(mention.get("ner_score", 0.5))
    return (r * float(best.get("norm_score", 1.0 / 3.0)) * probs[status]) / max(1.0 - r, EPS)


def filtered_predictions(cache, threshold, scorer):
    output = []
    for row in cache:
        mentions = [m for m in row.get("mentions", [])
                    if (v := scorer(m)) is not None and v > threshold]
        output.append(greedy_turn({**row, "mentions": mentions}))
    return output


def score_rows(rows, raw_labels, norms, threshold=0.5):
    result = {}
    for rule in RULES:
        predictions = aggregate_predictions(rows, threshold=threshold, strategy=rule)
        result[rule] = evaluate_global(predictions, raw_labels, norms, skip_empty_gold=True)
    return result


def tune_filter(cache, raw_labels, norms, scorer):
    scores = []
    for threshold in GRID:
        preds = filtered_predictions(cache, threshold, scorer)
        metric = score_rows(preds, raw_labels, norms)["max_confidence"]
        scores.append((threshold, metric["symptom_status"]["f1"]))
    return max(scores, key=lambda pair: (pair[1], pair[0]))


def summarize(values):
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "per_seed": values}


def main():
    norms = read_json(MAPPINGS)[0]
    raw = MAPPINGS.parent
    labels = {
        "internal_val": read_json(raw / "IMCS-CMDD_dev.json"),
        "official_dev": read_json(raw / "IMCS-CMDD_test.json"),
    }
    cache_dir = RUN / "ablation" / "cache"
    report = {"grid": GRID, "per_seed": {}}
    acc = defaultdict(lambda: defaultdict(list))
    for seed in SEEDS:
        val_cache = read_json(cache_dir / f"candidates_internal_val_seed{seed:04d}_ehealth-bge.json")
        dev_cache = read_json(cache_dir / f"candidates_official_dev_seed{seed:04d}_ehealth-bge.json")
        nrc_rows = decode_nrc_rows(dev_cache)
        greedy_rows = [greedy_turn(item) for item in dev_cache]
        greedy_tau05 = score_rows(greedy_rows, labels["official_dev"], norms)["max_confidence"]
        nrc_tau05 = score_rows(nrc_rows, labels["official_dev"], norms)["max_confidence"]

        # --- 实验1：调优的联合得分（eta）与margin（delta）过滤器 ---
        eta, eta_val = tune_filter(val_cache, labels["internal_val"], norms, pi_value)
        theta, margin_val = tune_filter(val_cache, labels["internal_val"], norms, margin_value)
        pi_metrics = score_rows(filtered_predictions(dev_cache, eta, pi_value),
                                labels["official_dev"], norms)["max_confidence"]
        margin_metrics = score_rows(filtered_predictions(dev_cache, theta, margin_value),
                                    labels["official_dev"], norms)["max_confidence"]

        # --- 实验2：tau = 0重新聚合 ---
        greedy_tau0 = score_rows(greedy_rows, labels["official_dev"], norms, threshold=0.0)["max_confidence"]
        nrc_tau0 = score_rows(nrc_rows, labels["official_dev"], norms, threshold=0.0)["max_confidence"]

        report["per_seed"][str(seed)] = {
            "greedy_tau05": greedy_tau05, "nrc_tau05": nrc_tau05,
            "joint_eta_selected": eta, "joint_internal_gssi": eta_val, "joint_official": pi_metrics,
            "margin_theta_selected": theta, "margin_delta": math.log(theta),
            "margin_internal_gssi": margin_val, "margin_official": margin_metrics,
            "greedy_tau0": greedy_tau0, "nrc_tau0": nrc_tau0,
        }
        for variant, metric in (("greedy_tau05", greedy_tau05), ("nrc_tau05", nrc_tau05),
                                ("joint", pi_metrics), ("margin", margin_metrics),
                                ("greedy_tau0", greedy_tau0), ("nrc_tau0", nrc_tau0)):
            for endpoint in ("symptom_status", "symptom_only"):
                for key in ("precision", "recall", "f1"):
                    acc[variant][f"{endpoint}.{key}"].append(metric[endpoint][key])
        print(f"[seed {seed}] eta*={eta:g} theta*={theta:g} "
              f"joint GSSI={pi_metrics['symptom_status']['f1']:.4f} "
              f"margin GSSI={margin_metrics['symptom_status']['f1']:.4f} "
              f"greedy(t0)={greedy_tau0['symptom_status']['f1']:.4f} "
              f"nrc(t0)={nrc_tau0['symptom_status']['f1']:.4f}", flush=True)

    report["summary"] = {
        variant: {metric: summarize(values) for metric, values in metrics.items()}
        for variant, metrics in acc.items()
    }
    out = HERE / "filters_tau0_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"saved {out}", flush=True)
    for variant in ("greedy_tau05", "nrc_tau05", "joint", "margin", "greedy_tau0", "nrc_tau0"):
        s = report["summary"][variant]
        print(f"{variant}: GSSI P/R/F1 = {s['symptom_status.precision']['mean']:.4f}/"
              f"{s['symptom_status.recall']['mean']:.4f}/{s['symptom_status.f1']['mean']:.4f}"
              f" | GSI F1 = {s['symptom_only.f1']['mean']:.4f}", flush=True)
    print("cutoffs eta*:", [report["per_seed"][k]["joint_eta_selected"] for k in report["per_seed"]], flush=True)
    print("cutoffs delta*:", [round(report["per_seed"][k]["margin_delta"], 3) for k in report["per_seed"]], flush=True)


if __name__ == "__main__":
    main()
