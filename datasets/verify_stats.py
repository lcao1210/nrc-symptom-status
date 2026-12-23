"""重算原始划分中文档级的提及/状态统计。

用法：
    python datasets/verify_stats.py [raw_dir] [split ...]
默认datasets/raw（IMCS-V2）和train/dev划分。
"""

import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("DATA_DIR_RAW", os.path.join(HERE, "raw"))
PREFIX = os.environ.get("DATASET_PREFIX", "IMCS-V2_")


def analyze(name):
    path = os.path.join(RAW, f"{PREFIX}{name}.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    n = len(data)
    types = Counter()
    st_all = Counter()
    st_sym = Counter()
    tot_all = tot_sym = 0
    for did, d in data.items():
        for u in d["dialogue"]:
            norms = u.get("symptom_norm") or []
            types_list = u.get("symptom_type") or []
            local = u.get("local_implicit_info") or {}
            for t, ty in zip(norms, types_list):
                types[ty] += 1
                tot_all += 1
                s = str(local.get(t))
                st_all[s] += 1
                if ty in ("症状", "Symptom", "symptom"):
                    tot_sym += 1
                    st_sym[s] += 1
    print(f"=== {name} ===")
    print("symptom_type distribution:", dict(types))
    print(f"all mentions: {tot_all}, Symptom-type mentions: {tot_sym}, avg/dlg: {tot_sym/n:.2f}")
    print("status (all):", dict(st_all))
    print("status (Symptom only):", dict(st_sym))
    tot1 = sum(v for k, v in st_sym.items() if k in ("0", "1", "2"))
    if tot1:
        print(f"present share (Symptom only): {100*st_sym['1']/tot1:.1f}%")
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and not args[0].startswith("split"):
        RAW = args[0]
        splits = args[1:] or ["train", "dev"]
    else:
        splits = args or ["train", "dev"]
    for split in splits:
        analyze(split)
