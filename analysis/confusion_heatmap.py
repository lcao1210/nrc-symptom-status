#!/usr/bin/env python
"""绘制NRC最终配置下逐seed的状态混淆矩阵。

读取NRC运行的逐seed metrics JSON，为每个seed渲染一个混淆矩阵子图
（行 = 金标准状态，按行归一化的recall），单行排布并共享色标，
适合双栏figure* 环境。

用法:
    python analysis/confusion_heatmap.py <run_dir> <out.png> [split]
"""
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6,
})

LABELS = ["absent", "present", "unknown"]


def main():
    run_dir, out_path = sys.argv[1], sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "official_development"

    paths = sorted(glob.glob(os.path.join(run_dir, "seed-*", split, "metrics_*.json")))
    if len(paths) != 5:
        print(f"warning: found {len(paths)} seed metric files, expected 5")
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.0), dpi=300,
                             gridspec_kw={"wspace": 0.45, "hspace": 0.5})
    im = None
    for ax, path in zip(axes.ravel(), paths):
        with open(path, encoding="utf-8") as fh:
            cm = np.array(json.load(fh)["global"]["confusion_matrix"])
        row = cm / cm.sum(axis=1, keepdims=True) * 100
        seed = re.search(r"seed-(\d{4})", path).group(1)
        im = ax.imshow(row, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(3), LABELS, fontsize=7)
        ax.set_yticks(range(3), LABELS, fontsize=7)
        ax.tick_params(length=2, width=0.5)
        ax.set_title(f"seed {int(seed)}", fontsize=8)
        for i in range(3):
            for j in range(3):
                color = "white" if row[i, j] > 55 else "0.15"
                ax.text(j, i, f"{row[i, j]:.1f}%", ha="center", va="center",
                        fontsize=7, color=color)
    axes.ravel()[-1].axis("off")
    cbar = fig.colorbar(im, ax=axes.ravel()[-1], fraction=0.9, pad=0.0)
    cbar.set_label("Row %", fontsize=7)
    cbar.ax.tick_params(labelsize=6.5, length=2, width=0.5)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path} ({len(paths)} seed panels)")


if __name__ == "__main__":
    import json
    main()
