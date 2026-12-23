#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2语料上针对NRC输入的温度缩放敏感性分析。

逐seed在内部验证划分上为每个阶段拟合一个温度：
  r: sigmoid(logit(r)/T)的二元NLL，标签为"mention实体是金标准词"
  s: sigmoid(logit(s)/T)的二元NLL，标签为"最优norm是金标准词"
  p: softmax(log(p)/T)的三分类NLL，标签为金标准状态，仅统计最优norm
     为金标准词的mention
随后用冻结的NRC规则和共享的tau=0.5发射门限（消费校准后的p），在
四种校准变体（三者全用、仅r、仅s、仅p）下重新解码官方dev，报告
GSSI/GSI及保留mention比例。

仅用标准库。锚点：未校准的greedy/NRC必须复现下列逐seed数值（来自
冻结运行；若缓存不同，请用filter_comparison.py重新生成）。

    python analysis/temperature_scaling.py

将NRC_RUN_DIR设为运行目录（默认runs/experiment-imcs-v2）。
输出：本脚本同目录下的temperature_scaling_report.json。
"""
import json
import math
import os
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN = Path(os.environ.get("NRC_RUN_DIR", REPO / "runs" / "experiment-imcs-v2"))
CACHE = RUN / "ablation" / "cache"
DATASETS = REPO / "datasets" / "raw"
SEEDS = (42, 43, 44, 45, 46)
EPS = 1e-8
SPLIT_SEED = 42
VAL_FRACTION = 0.15

GREEDY_ANCHOR = {42: 0.753473, 43: 0.752962, 44: 0.752917, 45: 0.748625, 46: 0.743746}
NRC_ANCHOR = {42: 0.759579, 43: 0.761155, 44: 0.760643, 45: 0.756511, 46: 0.753599}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


# ---- 划分重建（逐字复刻data/experiment.py的逻辑）----
def canonical_dialogue_signature(dialogue):
    turns = []
    for turn in dialogue["dialogue"]:
        speaker = unicodedata.normalize("NFKC", str(turn["speaker"]))
        sentence = unicodedata.normalize("NFKC", str(turn["sentence"]))
        speaker = re.sub(r"\s+", " ", speaker).strip()
        sentence = re.sub(r"\s+", " ", sentence).strip()
        turns.append(f"{speaker}\t{sentence}")
    return "\n".join(turns)


def deduplicate_train_against_dev(train_data, dev_data):
    dev_signatures = {canonical_dialogue_signature(v): k for k, v in dev_data.items()}
    retained = {k: v for k, v in train_data.items() if canonical_dialogue_signature(v) not in dev_signatures}
    return retained, []


def split_dialogues(data, validation_fraction, seed):
    dialogue_ids = sorted(data)
    rng = random.Random(seed)
    rng.shuffle(dialogue_ids)
    n_validation = max(1, round(len(dialogue_ids) * validation_fraction))
    validation_ids = set(dialogue_ids[:n_validation])
    train = {k: v for k, v in data.items() if k not in validation_ids}
    validation = {k: v for k, v in data.items() if k in validation_ids}
    return train, validation, sorted(validation_ids)


def rebuild_labels():
    raw_train = read_json(DATASETS / "IMCS-V2_train.json")
    raw_dev = read_json(DATASETS / "IMCS-V2_dev.json")
    deduplicated, _ = deduplicate_train_against_dev(raw_train, raw_dev)
    _, internal_val, _ = split_dialogues(deduplicated, VAL_FRACTION, SPLIT_SEED)
    return {"internal_val": internal_val, "official_dev": raw_dev}


def turn_gold(raw_labels):
    """从local_implicit_info构造(dialogue_id, sentence_id) -> {term: status}。"""
    gold = {}
    for did, case in raw_labels.items():
        for turn in case["dialogue"]:
            info = turn.get("local_implicit_info") or {}
            gold[(str(did), str(turn.get("sentence_id")))] = {k: int(v) for k, v in info.items()}
    return gold


# ---- 指标复刻（utils/metrics.py）----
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


def aggregate_predictions(result_lst, threshold=0.5):
    grouped = defaultdict(lambda: defaultdict(list))
    for result in result_lst:
        for index, (norm, label, confidence) in enumerate(zip(
            result.get("norm", []), result.get("clf", []), result.get("prob", [])
        )):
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


def evaluate_global(result_dict, label_dict, norms):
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
    return {
        "symptom_status": {"precision": p1, "recall": r1, "f1": f1},
        "symptom_only": {"precision": p2, "recall": r2, "f1": f2},
    }


# ---- 评分辅助函数 ----
def logit(p):
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


def sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    z = math.exp(x)
    return z / (1 + z)


def softmax3(logits):
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [v / s for v in exps]


def fit_binary_temperature(scores, labels):
    def nll(t):
        total = 0.0
        for x, y in zip(scores, labels):
            q = min(max(sigmoid(logit(x) / t), 1e-12), 1 - 1e-12)
            total -= math.log(q) if y else math.log(1 - q)
        return total / len(scores)
    return fit_1d(nll)


def fit_multiclass_temperature(prob_rows, labels):
    def nll(t):
        total = 0.0
        for probs, y in zip(prob_rows, labels):
            logits = [math.log(max(p, 1e-12)) for p in probs]
            cal = softmax3([v / t for v in logits])
            total -= math.log(max(cal[y], 1e-12))
        return total / len(prob_rows)
    return fit_1d(nll)


def fit_1d(objective):
    lo, hi = math.log(0.05), math.log(20.0)
    best_t, best_v = 1.0, objective(1.0)
    for i in range(121):
        t = math.exp(lo + (hi - lo) * i / 120)
        v = objective(t)
        if v < best_v:
            best_t, best_v = t, v
    for _ in range(3):
        span = (hi - lo) / 12
        center = math.log(best_t)
        lo2, hi2 = center - span, center + span
        for i in range(61):
            t = math.exp(lo2 + (hi2 - lo2) * i / 60)
            v = objective(t)
            if v < best_v:
                best_t, best_v = t, v
    return best_t, best_v


def best_candidate(mention):
    candidates = mention.get("candidates") or []
    if not candidates:
        return None
    best = max(candidates, key=lambda c: float(c.get("norm_score", 0.0)))
    probs = [float(v) for v in best.get("status_probs", [])]
    if len(probs) != 3:
        return None
    return best, max(range(3), key=lambda i: probs[i]), probs


def decode_variant(cache, gold, tr, ts, tp, use_nrc):
    """用校准后的得分重建轮次行；可选地应用NRC规则。"""
    rows = []
    kept = total = 0
    for item in cache:
        norm, clf, prob, probs = [], [], [], []
        for mention in item.get("mentions", []):
            sel = best_candidate(mention)
            if sel is None:
                continue
            best, status, praw = sel
            r = float(mention.get("ner_score", 0.5))
            s = float(best.get("norm_score", 1.0 / 3.0))
            rc = sigmoid(logit(r) / tr) if tr is not None else r
            sc = sigmoid(logit(s) / ts) if ts is not None else s
            pc_raw = [max(v, 1e-12) for v in praw]
            pc = softmax3([math.log(v) / tp for v in pc_raw]) if tp is not None else praw
            total += 1
            if use_nrc:
                if math.log(max(rc, EPS)) + math.log(max(sc, EPS)) + math.log(max(pc[status], EPS)) < \
                   math.log(max(1.0 - rc, EPS)):
                    continue
            norm.append(str(best.get("norm", "")))
            clf.append(int(status))
            prob.append(float(pc[status]))
            probs.append([float(v) for v in pc])
        kept += len(norm)
        rows.append({
            "id": item["id"], "sentence_id": item.get("sentence_id", -1),
            "sentence": item.get("sentence", ""), "norm": norm, "clf": clf,
            "prob": prob, "probs": probs,
        })
    return rows, kept, total


def main():
    norms = read_json(DATASETS / "mappings.json")[0]
    labels = rebuild_labels()
    gold = {split: turn_gold(labels[split]) for split in labels}
    report = {"per_seed": {}, "temperatures": {}}

    for seed in SEEDS:
        val_cache = read_json(CACHE / f"candidates_internal_val_seed{seed:04d}_ehealth-bge.json")
        dev_cache = read_json(CACHE / f"candidates_official_dev_seed{seed:04d}_ehealth-bge.json")

        r_scores, r_labels, s_scores, s_labels, p_rows, p_labels = [], [], [], [], [], []
        for item in val_cache:
            key = (str(item["id"]), str(item.get("sentence_id")))
            turn_terms = gold["internal_val"].get(key, {})
            for mention in item.get("mentions", []):
                sel = best_candidate(mention)
                if sel is None:
                    continue
                best, status, praw = sel
                entity = str(mention.get("entity", ""))
                best_norm = str(best.get("norm", ""))
                r_scores.append(float(mention.get("ner_score", 0.5)))
                r_labels.append(int(entity in turn_terms))
                s_scores.append(float(best.get("norm_score", 1.0 / 3.0)))
                s_labels.append(int(best_norm in turn_terms))
                if best_norm in turn_terms:
                    p_rows.append([float(v) for v in praw])
                    p_labels.append(turn_terms[best_norm])
        tr, nll_r = fit_binary_temperature(r_scores, r_labels)
        ts, nll_s = fit_binary_temperature(s_scores, s_labels)
        tp, nll_p = fit_multiclass_temperature(p_rows, p_labels)
        report["temperatures"][str(seed)] = {
            "T_r": tr, "T_s": ts, "T_p": tp,
        }
        # T=1时的NLL，供参考
        def binary_nll_at(scores_, lbls_, t_):
            tot = 0.0
            for x, y in zip(scores_, lbls_):
                q = min(max(sigmoid(logit(x) / t_), 1e-12), 1 - 1e-12)
                tot -= math.log(q) if y else math.log(1 - q)
            return tot / len(scores_)
        def multi_nll_at(rows_, lbls_, t_):
            tot = 0.0
            for probs_, y in zip(rows_, lbls_):
                cal = softmax3([math.log(max(v, 1e-12)) / t_ for v in probs_])
                tot -= math.log(max(cal[y], 1e-12))
            return tot / len(rows_)
        report["temperatures"][str(seed)].update({
            "nll_r_T1": binary_nll_at(r_scores, r_labels, 1.0),
            "nll_r_fit": nll_r, "nll_s_T1": binary_nll_at(s_scores, s_labels, 1.0),
            "nll_s_fit": nll_s, "nll_p_T1": multi_nll_at(p_rows, p_labels, 1.0),
            "nll_p_fit": nll_p, "n_p_samples": len(p_labels),
        })

        variants = {
            "uncalibrated": (None, None, None),
            "all": (tr, ts, tp),
            "r_only": (tr, None, None),
            "s_only": (None, ts, None),
            "p_only": (None, None, tp),
        }
        per_variant = {}
        for name, (a, b, c) in variants.items():
            greedy_rows, gk, gtot = decode_variant(dev_cache, gold["official_dev"], a, b, c, use_nrc=False)
            nrc_rows, nk, ntot = decode_variant(dev_cache, gold["official_dev"], a, b, c, use_nrc=True)
            gm = evaluate_global(aggregate_predictions(greedy_rows, 0.5), labels["official_dev"], norms)
            nm = evaluate_global(aggregate_predictions(nrc_rows, 0.5), labels["official_dev"], norms)
            per_variant[name] = {
                "greedy": gm, "nrc": nm,
                "greedy_delta": gm["symptom_status"]["f1"] - GREEDY_ANCHOR[seed],
                "nrc_delta": nm["symptom_status"]["f1"] - NRC_ANCHOR[seed],
                "kept_rate_nrc": nk / ntot if ntot else None,
                "kept_rate_greedy": gk / gtot if gtot else None,
            }
        if abs(per_variant["uncalibrated"]["greedy"]["symptom_status"]["f1"] - GREEDY_ANCHOR[seed]) > 5e-6:
            raise SystemExit(f"[anchor] seed {seed} greedy mismatch {per_variant['uncalibrated']['greedy']['symptom_status']['f1']}")
        if abs(per_variant["uncalibrated"]["nrc"]["symptom_status"]["f1"] - NRC_ANCHOR[seed]) > 5e-6:
            raise SystemExit(f"[anchor] seed {seed} nrc mismatch {per_variant['uncalibrated']['nrc']['symptom_status']['f1']}")
        report["per_seed"][str(seed)] = per_variant
        print(f"[seed {seed}] T_r={tr:.3f} T_s={ts:.3f} T_p={tp:.3f} | anchors reproduced", flush=True)
        for name in variants:
            if name == "uncalibrated":
                continue
            v = per_variant[name]
            print(f"    {name}: greedy GSSI={v['greedy']['symptom_status']['f1']:.4f} "
                  f"nrc GSSI={v['nrc']['symptom_status']['f1']:.4f} "
                  f"delta={v['nrc']['symptom_status']['f1']-v['greedy']['symptom_status']['f1']:+.4f} "
                  f"nrc GSI={v['nrc']['symptom_only']['f1']:.4f} "
                  f"kept={v['kept_rate_nrc']:.4f}", flush=True)

    out = HERE / "temperature_scaling_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
