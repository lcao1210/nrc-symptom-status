"""轮次级（LSSI）配对bootstrap：NRC vs greedy，官方dev。

    python analysis/lssi_paired_bootstrap.py

对轮次（而非对话）重采样，采用与experiments/run_nrc_ablation.py中GSI
bootstrap相同的配对协议。用NRC_RUN_DIR指向运行目录（默认
runs/experiment-imcs-v2）。输出：本脚本同目录下的
lssi_paired_bootstrap.json。
"""
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

from experiments.run_nrc_ablation import (  # noqa: E402
    greedy_turn,
    decode_nrc_rows,
    load_cache,
    paired_bootstrap,
)

RUN = Path(os.environ.get("NRC_RUN_DIR", REPO / "runs" / "experiment-imcs-v2"))
CACHE = RUN / "ablation" / "cache"
RAW = REPO / "datasets" / "raw"
SEEDS = [42, 43, 44, 45, 46]
N_RESAMPLES = 10000


def set_f1(pred, gold):
    if not pred and not gold:
        return 1.0
    correct = len(pred & gold)
    precision = correct / len(pred) if pred else 0.0
    recall = correct / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def utterance_gold(norms):
    gold = {}
    with open(RAW / "IMCS-V2_dev.json", encoding="utf8") as fh:
        data = json.load(fh)
    for did, sample in data.items():
        for turn in sample["dialogue"]:
            pairs = {norms[sn] * 3 + int(st) for sn, st in zip(turn.get("symptom_norm", []), turn.get("symptom_type", []))}
            if pairs:
                gold[(str(did), str(turn["sentence_id"]))] = pairs
    return gold


def pred_pairs(row):
    return {norms[n] * 3 + int(c) for n, c in zip(row["norm"], row["clf"])}


norms = json.loads((RAW / "mappings.json").read_text(encoding="utf8"))[0]
gold_map = utterance_gold(norms)

out = {}
for seed in SEEDS:
    rows = load_cache(CACHE / f"candidates_official_dev_seed{seed:04d}_ehealth-bge.json")
    greedy = {(str(r["id"]), str(r["sentence_id"])): r for r in (greedy_turn(item) for item in rows)}
    nrc_rows = decode_nrc_rows(rows)
    nrc = {(str(r["id"]), str(r["sentence_id"])): r for r in nrc_rows}

    keys = [k for k in gold_map if k in greedy and k in nrc]
    keys.sort()
    rows_a = [{"utterance": k, "lssi_f1": set_f1(pred_pairs(nrc[k]), gold_map[k])} for k in keys]
    rows_b = [{"utterance": k, "lssi_f1": set_f1(pred_pairs(greedy[k]), gold_map[k])} for k in keys]

    mean_g = sum(r["lssi_f1"] for r in rows_b) / len(rows_b)
    mean_n = sum(r["lssi_f1"] for r in rows_a) / len(rows_a)
    rng = random.Random(20260903)
    boot = paired_bootstrap(rows_a, rows_b, "lssi_f1", N_RESAMPLES, rng)
    out[str(seed)] = {
        "n_utterances": len(keys),
        "greedy_lssi_mean": round(mean_g, 4),
        "nrc_lssi_mean": round(mean_n, 4),
        "delta_nrc_minus_greedy": boot["delta"],
        "ci95": boot["ci95"],
        "p_value": boot["p_value"],
    }
    print(seed, out[str(seed)], flush=True)

deltas = [v["delta_nrc_minus_greedy"] for v in out.values()]
pos_ci = sum(1 for v in out.values() if v["ci95"][0] > 0)
neg_ci = sum(1 for v in out.values() if v["ci95"][1] < 0)
sig = sum(1 for v in out.values() if v["p_value"] < 0.05)
summary = {
    "mean_delta": sum(deltas) / len(deltas),
    "seeds_ci_positive": pos_ci,
    "seeds_ci_negative": neg_ci,
    "seeds_p_lt_005": sig,
}
out["summary"] = summary
print("SUMMARY", summary)
(HERE / "lssi_paired_bootstrap.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8")
