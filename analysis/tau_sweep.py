#!/usr/bin/env python3
# -*- coding: utf8 -*-
"""发射门限敏感性：在tau ∈ {0.0,0.1,...,0.9} 上重新聚合greedy/NRC行。

V2主语料：行由冻结的候选缓存重建（greedy = 每个span取最优候选；
NRC = 冻结的null拒绝规则），并与已记录数值核对锚点。CMDD：以同样方式
从CMDD消融运行重建official_dev候选缓存。仅用标准库。

    python analysis/tau_sweep.py

设置NRC_RUN_DIR（默认runs/experiment-imcs-v2）和CMDD_RUN_DIR（默认
runs/experiment-cmdd）。输出：本脚本同目录下的tau_sweep_report.json。
"""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = Path(os.environ.get("NRC_RUN_DIR", REPO / "runs" / "experiment-imcs-v2"))
CMDD_RUN = Path(os.environ.get("CMDD_RUN_DIR", REPO / "runs" / "experiment-cmdd"))
SEEDS = (42, 43, 44, 45, 46)
TAUS = [round(v / 10, 1) for v in range(10)]
EPS = 1e-8
V2_GREEDY = {42: 0.753473, 43: 0.752962, 44: 0.752917, 45: 0.748625, 46: 0.743746}
V2_NRC = {42: 0.759579, 43: 0.761155, 44: 0.760643, 45: 0.756511, 46: 0.753599}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _set_scores(prediction, label):
    prediction, label = set(prediction), set(label)
    correct = len(prediction & label)
    precision = correct / len(prediction) if prediction else (1.0 if not label else 0.0)
    recall = correct / len(label) if label else (1.0 if not prediction else 0.0)
    f1 = 2 * correct / (len(prediction) + len(label)) if prediction or label else 1.0
    return precision, recall, f1


def compute_prf(preds, labels):
    scores = [_set_scores(p, l) for p, l in zip(preds, labels) if l]
    if not scores:
        return 0.0, 0.0, 0.0
    n = len(scores)
    return sum(s[0] for s in scores) / n, sum(s[1] for s in scores) / n, sum(s[2] for s in scores) / n


def aggregate(rows, threshold):
    grouped = defaultdict(lambda: defaultdict(list))
    for result in rows:
        for norm, label, confidence in zip(result.get("norm", []), result.get("clf", []), result.get("prob", [])):
            grouped[result["id"]][norm].append({
                "label": int(label), "confidence": float(confidence),
                "sentence_id": int(result.get("sentence_id", -1)),
            })
    output = {}
    for did, symptoms in grouped.items():
        output[did] = {}
        for symptom, mentions in symptoms.items():
            selected = max(mentions, key=lambda item: (item["confidence"], item["sentence_id"]))
            if selected["confidence"] > threshold:
                output[did][symptom] = str(selected["label"])
    return output


def evaluate(result_dict, label_dict, norms):
    label_symid, label_sym = {}, {}
    for did, content in label_dict.items():
        label = content["implicit_info"]["Symptom"]
        label_sym[did] = list(label.keys())
        label_symid[did] = [norms[sym] * 3 + int(res) for sym, res in label.items()]
    pred_symid, pred_sym = {}, {}
    for did, pred in result_dict.items():
        pred_sym[did] = list(pred.keys())
        pred_symid[did] = [norms[sym] * 3 + int(res) for sym, res in pred.items() if sym in norms]
    p1, r1, f1 = compute_prf([pred_symid.get(d, []) for d in label_symid], list(label_symid.values()))
    p2, r2, f2 = compute_prf([pred_sym.get(d, []) for d in label_sym], list(label_sym.values()))
    return f1, f2


def best_candidate(mention):
    candidates = mention.get("candidates") or []
    if not candidates:
        return None
    best = max(candidates, key=lambda c: float(c.get("norm_score", 0.0)))
    probs = [float(v) for v in best.get("status_probs", [])]
    if len(probs) != 3:
        return None
    return best, max(range(3), key=lambda i: probs[i]), probs


def rows_from_cache(item, use_nrc):
    norm, clf, prob = [], [], []
    for mention in item.get("mentions", []):
        sel = best_candidate(mention)
        if sel is None:
            continue
        best, status, probs = sel
        r = float(mention.get("ner_score", 0.5))
        s = float(best.get("norm_score", 1.0 / 3.0))
        p = probs[status]
        if use_nrc and math.log(max(r * s * p, EPS)) < math.log(max(1.0 - r, EPS)):
            continue
        norm.append(str(best.get("norm", "")))
        clf.append(int(status))
        prob.append(float(p))
    return {"id": item["id"], "sentence_id": item.get("sentence_id", -1), "norm": norm, "clf": clf, "prob": prob}


def main():
    report = {}
    # ---- V2 ----
    norms = read_json(REPO / "datasets" / "raw" / "mappings.json")[0]
    labels = read_json(REPO / "datasets" / "raw" / "IMCS-V2_dev.json")
    cache = RUN / "ablation" / "cache"
    v2 = {}
    for seed in SEEDS:
        rows = read_json(cache / f"candidates_official_dev_seed{seed:04d}_ehealth-bge.json")
        g, n = [rows_from_cache(x, False) for x in rows], [rows_from_cache(x, True) for x in rows]
        gf = evaluate(aggregate(g, 0.5), labels, norms)[0]
        nf = evaluate(aggregate(n, 0.5), labels, norms)[0]
        assert abs(gf - V2_GREEDY[seed]) < 5e-6 and abs(nf - V2_NRC[seed]) < 5e-6, f"V2 anchor seed {seed}"
        v2[seed] = (g, n)
    report["v2"] = sweep(v2, labels, norms)
    # ---- CMDD ----
    norms_c = read_json(REPO / "datasets" / "raw_cmdd" / "mappings.json")[0]
    labels_c = read_json(REPO / "datasets" / "raw_cmdd" / "IMCS-CMDD_test.json")
    cache_c = CMDD_RUN / "ablation" / "cache"
    cm = {}
    for seed in SEEDS:
        rows = read_json(cache_c / f"candidates_official_dev_seed{seed:04d}_ehealth-bge.json")
        cm[seed] = ([rows_from_cache(x, False) for x in rows],
                    [rows_from_cache(x, True) for x in rows])
    report["cmdd"] = sweep(cm, labels_c, norms_c)
    out = HERE / "tau_sweep_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


def sweep(per_seed, labels, norms):
    result = {}
    for tau in TAUS:
        gaps, gvals, nvals, pos = [], [], [], 0
        for seed in SEEDS:
            g, n = per_seed[seed]
            gf = evaluate(aggregate(g, tau), labels, norms)[0]
            nf = evaluate(aggregate(n, tau), labels, norms)[0]
            gaps.append(nf - gf)
            gvals.append(gf)
            nvals.append(nf)
            pos += nf > gf
        result[str(tau)] = {
            "greedy": sum(gvals) / 5, "nrc": sum(nvals) / 5,
            "delta": sum(gaps) / 5, "seeds_positive": pos,
        }
    return result


if __name__ == "__main__":
    main()
