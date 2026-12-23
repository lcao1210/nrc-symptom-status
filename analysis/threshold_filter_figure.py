"""调优后的span置信度过滤基线配图（需要本目录下的缓存与
filter_comparison.json）：

    python analysis/filter_comparison.py
    python analysis/threshold_filter_figure.py

在本目录写出threshold_filter_tuning_source.csv和
figure/threshold_filter_tuning（png/pdf/svg），并与报告逐个核对所选theta。
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import filter_comparison as analysis  # noqa: E402

FIGURE_DIR = HERE / "figure"
GRID = [round(value / 100, 2) for value in range(5, 100, 5)]
SEEDS = (42, 43, 44, 45, 46)

labels = analysis.labels_by_split()["internal_val"]
norms = analysis.norm_dict()
report = json.loads((HERE / "filter_comparison.json").read_text(encoding="utf-8"))
curves = {}
nrc_scores = {}
selected = {}

for seed in SEEDS:
    cache = analysis.cache_for(seed, "internal_val")
    values = []
    for theta in GRID:
        rows = analysis.filtered_predictions(
            cache,
            theta,
            lambda mention: float(mention.get("ner_score", 0.5)),
        )
        metrics, _ = analysis.score_predictions(rows, labels, norms, 0.5)
        values.append((theta, metrics["symptom_status"]["f1"]))
    curves[seed] = values
    selected[seed] = max(values, key=lambda pair: (pair[1], pair[0]))[0]
    nrc_rows = analysis.ablation.decode_nrc_rows(cache)
    nrc_metrics, _ = analysis.score_predictions(nrc_rows, labels, norms, 0.5)
    nrc_scores[seed] = nrc_metrics["symptom_status"]["f1"]
    expected = report["per_seed"][str(seed)]["selected_thresholds"]["span_confidence_theta"]
    if selected[seed] != expected:
        raise ValueError(f"seed {seed}: threshold disagrees with the analysis report")

csv_path = HERE / "threshold_filter_tuning_source.csv"
with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["seed", "theta", "span_filter_validation_gssi_f1", "nrc_validation_gssi_f1", "selected_theta"])
    for seed in SEEDS:
        for theta, score in curves[seed]:
            writer.writerow([seed, f"{theta:.2f}", f"{score:.8f}", f"{nrc_scores[seed]:.8f}", f"{selected[seed]:.2f}"])

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.6,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(3.5, 2.7))
colors = plt.get_cmap("tab10").colors
seed_handles = []

for index, seed in enumerate(SEEDS):
    color = colors[index]
    points = curves[seed]
    thetas = [point[0] for point in points]
    scores = [point[1] for point in points]
    line, = ax.plot(thetas, scores, color=color, lw=1.0, alpha=0.9, label=f"seed {seed}")
    seed_handles.append(line)
    ax.axhline(nrc_scores[seed], color=color, ls="--", lw=0.8, alpha=0.8)
    theta_star = selected[seed]
    score_star = dict(points)[theta_star]
    ax.plot([theta_star], [score_star], marker="o", ms=4.5, mfc=color,
            mec="black", mew=0.5, ls="none", zorder=5)

nrc_handle = Line2D([0], [0], color="0.35", ls="--", lw=0.8, label="NRC (seed-matched)")
ax.set_xlabel(r"Span-confidence threshold $\theta$")
ax.set_ylabel("Internal-validation GSSI")
ax.set_xticks([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
ax.set_ylim(0.725, 0.795)
ax.tick_params(length=2.5, width=0.6)
ax.legend(handles=seed_handles + [nrc_handle], fontsize=6.5, ncol=2,
          loc="lower left", frameon=False, handlelength=1.4, columnspacing=0.9)
fig.tight_layout(pad=0.4)

for suffix in ("png", "pdf", "svg"):
    kwargs = {"bbox_inches": "tight"}
    if suffix == "png":
        kwargs["dpi"] = 600
    fig.savefig(FIGURE_DIR / f"threshold_filter_tuning.{suffix}", **kwargs)

print(csv_path)
for seed in SEEDS:
    print(seed, f"theta={selected[seed]:.2f}", f"NRC={nrc_scores[seed]:.6f}")
