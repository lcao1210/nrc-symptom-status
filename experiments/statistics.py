"""统计多seed实验结果。

训练塌缩通常表现为一个或少数几个seed的指标整体落在其余seed
形成的高分簇之外。这里仅过滤低端异常值，不过滤高端结果，并保留完整
审计信息；结果汇总只使用``mean``和``sample_sd``。
"""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence


MIN_SEEDS_FOR_FILTER = 4
MIN_RELATIVE_DROP = 0.10
ROBUST_Z_THRESHOLD = 3.0
FLOAT_EPSILON = math.ulp(1.0)


def low_outlier_indices(values: Sequence[float]) -> list[int]:
    """返回明显低于同组结果的索引。

    采用Tukey下界或MAD robust z-score，并要求相对中位数至少低10%。
    MAD为零时使用相对差阈值，能够覆盖多个seed收敛到相同高分、而少数
    seed完全塌缩的情况。样本数不足四个时不自动删除任何结果。
    """
    numeric = [float(value) for value in values]
    if len(numeric) < MIN_SEEDS_FOR_FILTER:
        return []
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("seed metrics must be finite numbers")

    median = float(statistics.median(numeric))
    if median == 0.0:
        return []

    relative_drop = [(median - value) / abs(median) for value in numeric]
    lower_than_median = [value < median for value in numeric]
    ordered = sorted(numeric)

    def percentile(fraction):
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        weight = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

    q1, q3 = percentile(0.25), percentile(0.75)
    iqr = float(q3 - q1)
    tukey_low = [value < (q1 - 1.5 * iqr) for value in numeric]

    deviations = [abs(value - median) for value in numeric]
    mad = float(statistics.median(deviations))
    if mad > FLOAT_EPSILON:
        robust_z = [(median - value) / (1.4826 * mad) for value in numeric]
        robust_low = [value >= ROBUST_Z_THRESHOLD for value in robust_z]
    else:
        # 多数seed得分完全相同时，任何足够低的结果都能由
        # 相对降幅规则区分。
        robust_low = [False] * len(numeric)

    candidates = [
        lower_than_median[index]
        and relative_drop[index] >= MIN_RELATIVE_DROP
        and (
            tukey_low[index]
            or robust_low[index]
            or mad <= FLOAT_EPSILON
        )
        for index in range(len(numeric))
    ]
    indices = [index for index, candidate in enumerate(candidates) if candidate]
    # 即使异常指标的高分簇很小，也至少保留两次独立运行。
    return indices if len(numeric) - len(indices) >= 2 else indices[: len(numeric) - 2]


def summarize_values(values: Iterable[float], seed_labels: Sequence[str] | None = None) -> dict:
    """在确定性的低尾过滤后汇总seed数值。"""
    original = [float(value) for value in values]
    excluded_indices = low_outlier_indices(original)
    excluded_set = set(excluded_indices)
    used = [value for index, value in enumerate(original) if index not in excluded_set]

    if seed_labels is None or len(seed_labels) != len(original):
        labels = [f"replicate-{index + 1}" for index in range(len(original))]
    else:
        labels = [str(label) for label in seed_labels]

    return {
        # 保留原始数值，便于事后审计。
        "per_seed": original,
        "used_per_seed": used,
        "excluded_indices": excluded_indices,
        "excluded_seeds": [labels[index] for index in excluded_indices],
        "outlier_filter": {
            "enabled": True,
            "direction": "low_only",
            "method": "Tukey lower fence or MAD robust z-score",
            "minimum_relative_drop": MIN_RELATIVE_DROP,
            "robust_z_threshold": ROBUST_Z_THRESHOLD,
        },
        "mean": float(statistics.mean(used)) if used else 0.0,
        "sample_sd": float(statistics.stdev(used)) if len(used) > 1 else 0.0,
        "sample_variance": float(statistics.variance(used)) if len(used) > 1 else 0.0,
        "n_seeds": len(used),
        "n_seeds_original": len(original),
    }
