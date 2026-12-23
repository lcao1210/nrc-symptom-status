#!/usr/bin/env python
"""绘制span置信度过滤基线逐seed的调优曲线。

解析消融日志（由experiments/run_nrc_ablation.py写出）中最后一次运行的
[tune]块，在单一聚合规则下绘制每个seed的内部验证GSSI随全局阈值tau
变化的曲线，标出所选tau，并以NRC解码器作参考线。

用法:
    python analysis/threshold_filter_tuning.py <ablation.log> <out.png> [rule]
"""
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_MARKER = "===== NRC ablation started"
TAU_LINE = re.compile(r"^\s*tau=([\d.]+): internal-validation GSSI=([\d.]+)\s*$")
TUNE_LINE = re.compile(
    r"^\[tune\] seed (\d+) rule=([a-z_]+): tau=([\d.]+) \(internal-validation GSSI=([\d.]+)\)"
)


def parse_final_run(path):
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    start = max(i for i, ln in enumerate(lines) if RUN_MARKER in ln)
    curves, selected, buf = {}, {}, []
    for ln in lines[start + 1:]:
        m = TAU_LINE.match(ln)
        if m:
            buf.append((float(m.group(1)), float(m.group(2))))
            continue
        m = TUNE_LINE.match(ln)
        if m:
            seed, rule, tau = int(m.group(1)), m.group(2), float(m.group(3))
            curves[(seed, rule)] = list(buf)
            selected[(seed, rule)] = tau
            buf = []
            continue
        if ln.strip():
            buf = []
    return curves, selected


def main():
    log_path, out_path = sys.argv[1], sys.argv[2]
    rule = sys.argv[3] if len(sys.argv) > 3 else "max_confidence"
    curves, selected = parse_final_run(log_path)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
    })
    fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)

    colors = plt.get_cmap("tab10").colors
    for i, seed in enumerate(sorted({s for (s, r) in curves if r == rule})):
        pts = sorted(curves[(seed, rule)])
        taus = [p[0] for p in pts]
        gssis = [p[1] for p in pts]
        ax.plot(taus, gssis, color=colors[i], lw=1.0, alpha=0.85,
                label=f"seed {seed}")
        tau_star = selected[(seed, rule)]
        gssi_star = dict(pts)[tau_star]
        ax.plot([tau_star], [gssi_star], marker="o", ms=4.5, mfc=colors[i],
                mec="black", mew=0.5, ls="none", zorder=5)

    # 参考线：NRC（null拒绝）在内部验证集上的GSSI，五seed均值。
    nrc_gssi = 0.7855
    ax.axhline(nrc_gssi, color="0.35", ls="--", lw=0.9,
               label="NRC (null rejection)")

    ax.set_xlabel(r"Span-confidence threshold $\theta$")
    ax.set_ylabel("Internal-validation GSSI")
    ax.set_xticks([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    ax.set_ylim(0.725, 0.795)
    ax.tick_params(length=2.5, width=0.6)
    ax.legend(fontsize=6.5, ncol=2, loc="lower left", frameon=False,
              handlelength=1.4, columnspacing=0.9)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path}")
    for (seed, r), tau in sorted(selected.items()):
        if r == rule:
            print(f"seed {seed} {r}: tau={tau}")


if __name__ == "__main__":
    main()
