"""为已完成的NRC运行生成跨seed报告。

报告阶段刻意保持只读：它只消费``pipeline.inference``写出的metrics JSON
文件，不训练、不解码、也不改动模型选择。NRC指标同时报告内部验证和官方
开发集；若贪心解码产物也存在，可用``--include-greedy``附加greedy对比。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.statistics import summarize_values


METRIC_PATHS = {
    "lssi": "local.f1",
    "gssi": "global.symptom_status.f1",
    "gsi": "global.symptom_only.f1",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def get_path(value: Any, path: str) -> Any:
    current = value
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def seed_tag(seed: int) -> str:
    return f"seed-{int(seed):04d}"


def find_metric_file(seed_root: Path, decoder: str, split: str, aggregator: str) -> tuple[Path | None, str | None]:
    """定位某次decoder/split运行产出的唯一metrics文件。

    NRC启动器把run标签写进文件名，因此只匹配稳定前缀，让报告兼容
    任意run标签。匹配到多个文件时视为歧义，而非静默选择其一。
    """

    output_dir = seed_root / ("internal_validation" if split == "internal" else "official_development")
    pattern = f"metrics_{decoder}-{split}-*_{aggregator}.json"
    matches = sorted(output_dir.glob(pattern))
    if not matches:
        return None, f"no file matching {output_dir / pattern}"
    if len(matches) > 1:
        return None, "multiple matching files: " + ", ".join(str(path) for path in matches)
    return matches[0], None


def load_record(seed: int, path: Path) -> tuple[dict[str, Any], list[str]]:
    payload = read_json(path)
    values: dict[str, float] = {}
    missing: list[str] = []
    for metric, metric_path in METRIC_PATHS.items():
        value = get_path(payload, metric_path)
        if value is None:
            missing.append(f"{metric} ({metric_path})")
        else:
            values[metric] = float(value)
    return {
        "seed": seed_tag(seed),
        "metrics": str(path),
        "values": values,
        "decoder": payload.get("decoder"),
        "aggregator": payload.get("aggregator"),
        "decoder_parameters": payload.get("decoder_parameters", {}),
        "nrc": payload.get("nrc"),
    }, missing


def summarize_metric(records: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    available = [record for record in records if metric in record["values"]]
    if not available:
        return None
    values = [record["values"][metric] for record in available]
    labels = [record["seed"] for record in available]
    return summarize_values(values, seed_labels=labels)


def summarize_optional_values(records: list[dict[str, Any]], value_getter) -> dict[str, Any] | None:
    values = []
    labels = []
    for record in records:
        value = value_getter(record)
        if value is not None:
            values.append(float(value))
            labels.append(record["seed"])
    return summarize_values(values, seed_labels=labels) if values else None


def build_decoder_report(
    run_dir: Path,
    seeds: list[int],
    decoder: str,
    aggregator: str,
) -> dict[str, Any]:
    records_by_split: dict[str, list[dict[str, Any]]] = {"internal": [], "official": []}
    missing: list[dict[str, str]] = []

    for seed in seeds:
        seed_root = run_dir / seed_tag(seed)
        for split in records_by_split:
            path, reason = find_metric_file(seed_root, decoder, split, aggregator)
            result_id = f"{decoder}.{seed_tag(seed)}.{split}"
            if path is None:
                missing.append({"id": result_id, "reason": reason or "metrics file not found"})
                continue
            record, missing_metrics = load_record(seed, path)
            if missing_metrics:
                missing.append({
                    "id": result_id,
                    "reason": "missing metric fields: " + ", ".join(missing_metrics),
                })
            records_by_split[split].append(record)

    split_reports: dict[str, Any] = {}
    for split, records in records_by_split.items():
        metric_summaries = {
            metric: summarize_metric(records, metric)
            for metric in METRIC_PATHS
        }
        path_score_summary = summarize_optional_values(
            records,
            lambda record: (record.get("nrc") or {}).get("mean_path_score"),
        )
        split_reports[split] = {
            "status": "complete" if len(records) == len(seeds) and all(metric_summaries.values()) else "incomplete",
            "metrics": metric_summaries,
            "nrc_mean_path_score": path_score_summary,
            "per_seed": records,
        }

    decoder_parameters = {}
    for split in records_by_split.values():
        if split:
            decoder_parameters = split[0].get("decoder_parameters", {})
            break

    return {
        "decoder": decoder,
        "aggregator": aggregator,
        "decoder_parameters": decoder_parameters,
        "internal_validation": split_reports["internal"],
        "official_development": split_reports["official"],
        "missing": missing,
        "status": "complete" if not missing and all(
            split_reports[split]["status"] == "complete" for split in records_by_split
        ) else "incomplete",
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    seeds = [int(value) for value in parse_csv(args.seeds)]
    if not seeds:
        raise ValueError("At least one NRC seed is required")

    nrc = build_decoder_report(run_dir, seeds, "nrc", args.aggregator)
    decoders: dict[str, Any] = {"nrc": nrc}
    missing = list(nrc["missing"])

    if args.include_greedy:
        greedy = build_decoder_report(run_dir, seeds, "greedy", args.aggregator)
        decoders["greedy"] = greedy
        if greedy["status"] != "complete":
            missing.extend(greedy["missing"])

    comparisons: dict[str, Any] = {}
    if "greedy" in decoders:
        for split in ("internal_validation", "official_development"):
            comparisons[split] = {}
            u_metrics = decoders["nrc"][split]["metrics"]
            greedy_metrics = decoders["greedy"][split]["metrics"]
            for metric in METRIC_PATHS:
                if u_metrics.get(metric) and greedy_metrics.get(metric):
                    comparisons[split][metric] = {
                        "nrc_minus_greedy_mean": round(
                            float(u_metrics[metric]["mean"]) - float(greedy_metrics[metric]["mean"]),
                            10,
                        )
                    }

    warnings = []
    if len(seeds) < 5:
        warnings.append("Fewer than five seeds were supplied; this is not the full default seed protocol.")
    if args.include_greedy and decoders["greedy"]["status"] != "complete":
        warnings.append("Greedy comparison was requested but one or more greedy metrics files are missing.")

    return {
        "schema_version": "nrc-report-v1",
        "status": "complete" if nrc["status"] == "complete" and not (
            args.include_greedy and decoders["greedy"]["status"] != "complete"
        ) else "incomplete",
        "source": {
            "run_dir": str(run_dir),
            "experiment_dir": str(args.experiment_dir) if args.experiment_dir else None,
        },
        "protocol": {
            "model": args.model,
            "recaller": args.recaller,
            "seeds": seeds,
            "aggregator": args.aggregator,
            "metric_paths": METRIC_PATHS,
            "official_development_role": "final evaluation only",
        },
        "decoders": decoders,
        "comparisons": comparisons,
        "missing": missing,
        "warnings": warnings,
    }


def format_summary(stat: dict[str, Any] | None) -> str:
    if stat is None:
        return "--"
    mean = float(stat["mean"])
    if int(stat.get("n_seeds", 1)) > 1:
        return f"{mean:.4f} ± {float(stat['sample_sd']):.4f}"
    return f"{mean:.4f}"


def format_n(stat: dict[str, Any] | None) -> str:
    if stat is None:
        return "--"
    return f"{stat.get('n_seeds', 0)}/{stat.get('n_seeds_original', 0)}"


def render_markdown(report: dict[str, Any]) -> str:
    protocol = report["protocol"]
    lines = [
        "# NRC Report",
        "",
        f"- Status: `{report['status']}`",
        f"- Model: `{protocol['model']}`",
        f"- Recaller: `{protocol['recaller']}`",
        f"- Seeds: `{', '.join(str(seed) for seed in protocol['seeds'])}`",
        f"- Run directory: `{report['source']['run_dir']}`",
        "",
        "Metrics are read from saved predictions; this report does not retrain models or tune on official development data.",
        "",
        "## Aggregate metrics",
        "",
        "| Decoder | Split | LSSI F1 | GSSI F1 | GSI F1 | n used/original |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for decoder_name, decoder_report in report["decoders"].items():
        display_name = "NRC" if decoder_name == "nrc" else "Greedy"
        for split_key, split_label in (("internal_validation", "Internal validation"), ("official_development", "Official development")):
            metrics = decoder_report[split_key]["metrics"]
            primary = metrics.get("gssi")
            lines.append(
                f"| {display_name} | {split_label} | {format_summary(metrics.get('lssi'))} | "
                f"{format_summary(primary)} | {format_summary(metrics.get('gsi'))} | {format_n(primary)} |"
            )

    lines.extend(["", "## Per-seed metrics", "", "| Decoder | Split | Seed | LSSI F1 | GSSI F1 | GSI F1 | Metrics JSON |", "| --- | --- | --- | ---: | ---: | ---: | --- |"])
    for decoder_name, decoder_report in report["decoders"].items():
        display_name = "NRC" if decoder_name == "nrc" else "Greedy"
        for split_key, split_label in (("internal_validation", "Internal validation"), ("official_development", "Official development")):
            for record in decoder_report[split_key]["per_seed"]:
                values = record["values"]
                lines.append(
                    f"| {display_name} | {split_label} | {record['seed']} | "
                    f"{values.get('lssi', float('nan')):.4f} | {values.get('gssi', float('nan')):.4f} | "
                    f"{values.get('gsi', float('nan')):.4f} | `{record['metrics']}` |"
                )

    if report["comparisons"]:
        lines.extend(["", "## NRC minus greedy mean", "", "| Split | LSSI F1 | GSSI F1 | GSI F1 |", "| --- | ---: | ---: | ---: |"])
        for split_key, split_label in (("internal_validation", "Internal validation"), ("official_development", "Official development")):
            comparison = report["comparisons"].get(split_key, {})
            lines.append(
                f"| {split_label} | {comparison.get('lssi', {}).get('nrc_minus_greedy_mean', '--')} | "
                f"{comparison.get('gssi', {}).get('nrc_minus_greedy_mean', '--')} | "
                f"{comparison.get('gsi', {}).get('nrc_minus_greedy_mean', '--')} |"
            )

    if report["missing"]:
        lines.extend(["", "## Missing or invalid results", ""])
        lines.extend(f"- `{item['id']}`: {item['reason']}" for item in report["missing"])
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a cross-seed NRC report")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--experiment-dir")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--model", default="ehealth")
    parser.add_argument("--recaller", default="bge")
    parser.add_argument("--aggregator", default="max_confidence")
    parser.add_argument("--include-greedy", action="store_true")
    args = parser.parse_args()

    report = build_report(args)
    report_dir = Path(args.report_dir)
    json_path = report_dir / "nrc_report.json"
    markdown_path = report_dir / "nrc_report.md"
    write_json(json_path, report)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(report), encoding="utf8")
    print(json.dumps({
        "status": report["status"],
        "report_dir": str(report_dir),
        "json": str(json_path),
        "markdown": str(markdown_path),
        "missing": len(report["missing"]),
        "warnings": len(report["warnings"]),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
