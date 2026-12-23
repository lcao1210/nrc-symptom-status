"""为Qwen提示词条件生成独立报告。"""

import argparse
import json
from pathlib import Path


def read_json(path):
    with open(path, "r", encoding="utf8") as handle:
        return json.load(handle)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def format_metric(value):
    return "n/a" if value is None else f"{float(value):.4f}"


def format_count(value):
    return "n/a" if value is None else str(int(value))


def load_condition_error_analysis(summary_path, record):
    """从summary或其metrics JSON读取归一化后的错误计数。"""
    analysis = record.get("error_analysis")
    if isinstance(analysis, dict) and analysis:
        return analysis

    raw_metrics_path = record.get("metrics_path")
    if not raw_metrics_path:
        return {}
    metrics_path = Path(raw_metrics_path)
    candidates = [metrics_path]
    if not metrics_path.is_absolute():
        candidates.extend([
            summary_path.parent / metrics_path.name,
            Path.cwd() / metrics_path,
        ])
    for candidate in candidates:
        if not candidate.exists():
            continue
        metrics = read_json(candidate)
        raw = metrics.get("error_analysis", {})
        if not isinstance(raw, dict):
            return {}
        status_mismatches = raw.get("status_mismatches")
        if status_mismatches is None:
            status_mismatches = sum(
                count for name, count in raw.items()
                if name.startswith("status_") and "_to_" in name
            )
        return {
            "correct_pairs": raw.get("correct"),
            "missed_gold": raw.get("missed"),
            "status_mismatches": status_mismatches,
            "spurious_predictions": raw.get("hallucination"),
            "total_labeled": raw.get("total_labeled"),
        }
    return {}


def build_report(summary_path):
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    protocol = summary.get("protocol", {})
    conditions = summary.get("conditions", [])
    warnings, missing, values, coverage = [], [], {}, {}
    required_metadata = ("served_model_revision", "inference_backend", "prompt_source_sha256", "test_sha256", "labels_sha256", "mapping_sha256")
    missing_metadata = [field for field in required_metadata if not protocol.get(field)]
    protocol_passed = (
        protocol.get("official_development_role") == "final evaluation only"
        and abs(float(protocol.get("temperature", 0.0)) - 0.2) < 1e-9
        and not missing_metadata
    )
    if not protocol_passed:
        warnings.append("Prompted-condition metadata are incomplete or violate the frozen evaluation protocol.")

    for record in conditions:
        result_id = "llm." + str(record.get("condition_id", "unknown"))
        for metric in ("gssi", "gsi"):
            if record.get(metric) is None:
                missing.append({"id": f"{result_id}.{metric}", "source": "llm_summary.conditions"})
            else:
                values[f"{result_id}.{metric}"] = record[metric]
        error_analysis = load_condition_error_analysis(summary_path, record)
        record["error_analysis"] = error_analysis
        for metric in (
            "correct_pairs", "missed_gold", "status_mismatches", "spurious_predictions",
        ):
            value = error_analysis.get(metric)
            if value is None:
                missing.append({"id": f"{result_id}.error.{metric}", "source": "llm metrics error_analysis"})
            else:
                values[f"{result_id}.error.{metric}"] = value
        retry_records = record.get("retry_records")
        if retry_records is None:
            missing.append({"id": f"{result_id}.error.retry_records", "source": "llm_summary.conditions"})
        else:
            values[f"{result_id}.error.retry_records"] = retry_records
        key = record.get("condition_id", result_id)
        coverage[key] = {name: record.get(name) for name in ("expected_prediction_records", "successful_prediction_records", "missing_prediction_records", "unexpected_prediction_records", "retry_records", "internal_retry_records")}
        coverage[key]["passed"] = bool(record.get("coverage_complete"))
        if not coverage[key]["passed"]:
            warnings.append(f"Prediction coverage is incomplete for condition: {key}")
    if not conditions:
        warnings.append("No LLM conditions were found in llm_summary.json.")

    return {
        "schema_version": "llm-report-v2", "status": "complete" if not missing and not warnings else "incomplete",
        "source": {"llm_summary": str(summary_path)}, "protocol": protocol, "values": values,
        "conditions": conditions,
        "paired_comparisons": summary.get("paired_comparisons", []),
        "checks": {"protocol": {"missing_metadata": missing_metadata, "passed": protocol_passed}, "coverage": {"conditions": coverage, "passed": all(item["passed"] for item in coverage.values())}, "missing_values": len(missing), "warning_count": len(warnings)},
        "missing": missing, "warnings": warnings,
    }


def render_markdown(report):
    protocol = report["protocol"]
    lines = [
        "# LLM Experiment Report", "", f"- Status: `{report['status']}`",
        f"- Dataset: `{protocol.get('dataset', 'unknown')}`",
        f"- Base model: `{protocol.get('base_model', 'unknown')}`",
        f"- Regimes: `{', '.join(protocol.get('regimes', []))}`",
        f"- Strategies: `{', '.join(protocol.get('strategies', []))}`",
        f"- Staged strategies: `{', '.join(protocol.get('staged_strategies', []))}`",
        f"- Temperature: `{protocol.get('temperature')}`",
        f"- Test dialogues: `{protocol.get('n_test_dialogues')}`",
        "", "## Condition Results", "",
        "| Condition | LSSI P/R/F1 | GSSI P/R/F1 | GSI P/R/F1 | Requests | Tokens | Seconds | Failed | Coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for record in report["conditions"]:
        stats = record.get("request_statistics") or {}
        gssi = "/".join(format_metric(record.get(key)) for key in ("gssi_precision", "gssi_recall", "gssi"))
        gsi = "/".join(format_metric(record.get(key)) for key in ("gsi_precision", "gsi_recall", "gsi"))
        lssi = "/".join(format_metric(record.get(key)) for key in ("lssi_precision", "lssi_recall", "lssi"))
        lines.append(
            f"| `{record.get('condition_label', record.get('condition_id'))}` | "
            f"{lssi} | {gssi} | {gsi} | "
            f"{format_count(stats.get('api_requests'))} | {format_count(stats.get('total_tokens'))} | "
            f"{format_metric(stats.get('request_seconds'))} | {record.get('failed_records', 0)} | "
            f"{'passed' if record.get('coverage_complete') else 'incomplete'} |"
        )
    lines.extend([
        "", "## Error Analysis", "",
        "| Condition | Correct pairs | Missed gold | Status mismatches | Spurious predictions | Retry records |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for record in report["conditions"]:
        analysis = record.get("error_analysis", {})
        lines.append(
            f"| `{record.get('condition_label', record.get('condition_id'))}` | "
            f"{format_count(analysis.get('correct_pairs'))} | "
            f"{format_count(analysis.get('missed_gold'))} | "
            f"{format_count(analysis.get('status_mismatches'))} | "
            f"{format_count(analysis.get('spurious_predictions'))} | "
            f"{format_count(record.get('retry_records'))} |"
        )
    comparisons = report.get("paired_comparisons", [])
    if comparisons:
        lines.extend([
            "", "## Paired Comparisons", "",
            "| Condition A − B | Metric | Delta | 95% CI | p | Dialogues |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for comparison in comparisons:
            for metric, values in comparison.get("comparisons", {}).items():
                interval = values.get("ci95", [])
                ci = "[" + ", ".join(format_metric(value) for value in interval) + "]"
                lines.append(
                    f"| `{comparison.get('condition_a')}` − `{comparison.get('condition_b')}` | "
                    f"{metric} | {format_metric(values.get('delta'))} | {ci} | "
                    f"{format_metric(values.get('p_value'))} | {comparison.get('n_dialogues')} |"
                )
    lines.extend(["", "## Status Class Metrics", ""])
    for record in report["conditions"]:
        classes = record.get("status_class_metrics", {})
        if not classes:
            continue
        lines.append(f"### {record.get('condition_label', record.get('condition_id'))}")
        lines.extend([
            "", "| Status | Precision | Recall | F1 | TP | FP | FN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for status, values in sorted(classes.items()):
            lines.append(
                f"| {status} | {format_metric(values.get('precision'))} | "
                f"{format_metric(values.get('recall'))} | {format_metric(values.get('f1'))} | "
                f"{format_count(values.get('tp'))} | {format_count(values.get('fp'))} | "
                f"{format_count(values.get('fn'))} |"
            )
    if report["missing"]:
        lines.extend(["", "## Missing Values", ""] + [f"- `{item['id']}` from `{item['source']}`" for item in report["missing"]])
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""] + [f"- {warning}" for warning in report["warnings"]])
    return "\n".join(lines) + "\n"



def main():
    parser = argparse.ArgumentParser(description="Build an LLM condition report")
    parser.add_argument("--llm-summary", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    report = build_report(args.llm_summary)
    output_dir = Path(args.output_dir)
    write_json(output_dir / "llm_report.json", report)
    (output_dir / "llm_report.md").parent.mkdir(parents=True, exist_ok=True)
    (output_dir / "llm_report.md").write_text(render_markdown(report), encoding="utf8")
    print(json.dumps({"status": report["status"], "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
