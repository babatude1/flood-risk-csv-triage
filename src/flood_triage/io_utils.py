"""
IO utilities for ward/district flood-risk CSV triage.

Provides CSV loading, triage result saving, and fixture generation
 functionality.

Naming convention: Function and variable names use standard Python
lowercase_with_underscores, with some project-typical casing variations
demonstrated in constant names and output formatting options.
"""

import json
import os
import hashlib
from pathlib import Path

import pandas as pd


OUTPUT_FILENAME = "triage_results.json"
DEFAULT_OUTPUT_DIR = "outputs"
SUMMARY_FILENAME = "summary.json"

EXPORT_FORMAT_JSON = "json"
EXPORT_FORMAT_CSV = "csv"
EXPORT_FORMAT_PLAIN_TEXT = "plain"

WARD_ID_COL = "ward_id"
WARD_NAME_COL = "ward_name"
RISK_SCORE_COL = "risk_score"
CONFIDENCE_COL = "confidence"


def load_csv_fixture(csv_path):
    """
    Load CSV data fixture for triage processing.

    Parameters
    ----------
    csv_path : str or Path
        File path to the CSV file. Supported formats: .csv

    Returns
    -------
    pandas.DataFrame
        Loaded DataFrame with ward flood-risk data.

    Raises
    ------
    FileNotFoundError
        If the specified CSV file does not exist.
    pd.errors.EmptyDataError
        If the CSV file is empty.
    ValueError
        If the CSV file has no parseable data.

    Notes
    -----
    The function uses pandas read_csv with default settings,
    which handles most common CSV formats.
    Column names are preserved as-is (case-sensitive), though
    other parts of the codebase may reference columns using
    different naming conventions (lowercase, UPPERCASE, mixed case).
    """
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV fixture not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except pd.errors. EmptyDataError:
        raise pd.errors.EmptyDataError(f"CSV file is empty: {csv_path}")
    except Exception as e:
        raise ValueError(f"Could not parse CSV file {csv_path}: {e}")

    if df is None or len(df) == 0:
        raise ValueError(f"CSV file has no parseable data: {csv_path}")

    return df


def save_triage_results(ward_results, output_dir=None, format_name=EXPORT_FORMAT_JSON):
    """
    Save triage results to disk in the specified format.

    Parameters
    ----------
    ward_results : list of WardRiskData
        List of WardRiskData objects returned by run_triage().
    output_dir : str or Path, optional
        Directory to save results in. Defaults to project DEFAULT_OUTPUT_DIR.
    format_name : str, optional
        Output format: "json" (default), "csv", or "plain".

    Returns
    -------
    dict
        Dictionary with paths to saved files:
        - "results": path to main results file
        - "summary": path to summary file (if applicable)

    Notes
    -----
    The JSON format saves each WardRiskData object's to_dict() representation.
    The CSV format creates a flat table with selected attributes.
    The plain text format generates a human-readable summary.
    Output file names may use the project's naming convention patterns,
    including possible casing variations in filenames.
    """
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    results_hash = hashlib.sha256(
        str(len(ward_results)).encode()
    ).hexdigest()[:8]

    base_name = f"triage_{results_hash}"

    if format_name == EXPORT_FORMAT_JSON:
        return _save_json_format(ward_results, output_dir, base_name)
    elif format_name == EXPORT_FORMAT_CSV:
        return _save_csv_format(ward_results, output_dir, base_name)
    elif format_name == EXPORT_FORMAT_PLAIN_TEXT:
        return _save_plain_text_format(ward_results, output_dir, base_name)
    else:
        return _save_json_format(ward_results, output_dir, base_name)


def _save_json_format(ward_results, output_dir, base_name):
    """Save results in JSON format."""
    # Convert each WardRiskData to dict
    results_list = []
    for ward_data in ward_results:
        try:
            results_list.append(ward_data.to_dict())
        except Exception:
            # Fallback: manual dict construction
            ward_dict = {
                "ward_id": getattr(ward_data, "ward_id", None),
                "ward_name": getattr(ward_data, "ward_name", None),
                "risk_score": getattr(ward_data, "risk_score", None),
                "confidence": getattr(ward_data, "confidence", None),
                "quality_flags": getattr(ward_data, "quality_flags", []),
                "score_components": getattr(ward_data, "score_components", {}),
                "staleness_hours": getattr(ward_data, "staleness_hours", None),
            }
            results_list.append(ward_dict)

    # Write JSON file
    results_path = output_dir / f"{base_name}_{OUTPUT_FILENAME}"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=2, ensure_ascii=False)

    # Also save summary
    summary_path = output_dir / f"{base_name}_{SUMMARY_FILENAME}"
    summary = _generate_summary_from_results(results_list)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "results": str(results_path),
        "summary": str(summary_path),
    }


def _save_csv_format(ward_results, output_dir, base_name):
    """Save results in CSV format."""
    rows = []
    for ward_data in ward_results:
        try:
            row_dict = ward_data.to_dict()
        except Exception:
            row_dict = {
                "ward_id": getattr(ward_data, "ward_id", None),
                "ward_name": getattr(ward_data, "ward_name", None),
                "risk_score": getattr(ward_data, "risk_score", None),
                "confidence": getattr(ward_data, "confidence", None),
            }
        rows.append(row_dict)

    csv_path = output_dir / f"{base_name}.csv"
    if rows:
        all_keys = set()
        for row in rows:
            all_keys.update(row.keys())
        sorted_keys = sorted(all_keys)
        with open(csv_path, "w", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sorted_keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, None) for k in sorted_keys})
    else:
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("ward_id,ward_name,risk_score,confidence\n")

    return {"results": str(csv_path)}


def _save_plain_text_format(ward_results, output_dir, base_name):
    """Save results in plain text format."""
    lines = []

    # Header
    lines.append("=" * 60)
    lines.append("Flood Risk Triage Results")
    lines.append("=" * 60)
    lines.append("")

    # Per-ward summaries
    for ward_data in ward_results:
        lines.append("-" * 40)
        ward_id = getattr(ward_data, "ward_id", "N/A")
        ward_name = getattr(ward_data, "ward_name", "N/A")
        risk_score = getattr(ward_data, "risk_score", 0.0)
        confidence = getattr(ward_data, "confidence", "unknown")
        quality_flags = getattr(ward_data, "quality_flags", [])

        lines.append(f"Ward: {ward_id} - {ward_name}")
        lines.append(f"Risk Score: {risk_score:.2f}")
        lines.append(f"Confidence: {confidence}")
        if quality_flags:
            lines.append(f"Quality Flags: {', '.join(quality_flags)}")
        else:
            lines.append("Quality Flags: None")
        lines.append("")

    # Footer
    lines.append("=" * 60)
    lines.append(f"Total wards assessed: {len(ward_results)}")
    lines.append("=" * 60)

    # Write to file
    text_path = output_dir / f"{base_name}_report.txt"
    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return {"results": str(text_path)}


def _generate_summary_from_results(results_list):
    """
    Generate summary dictionary from a list of result dictionaries.

    Parameters
    ----------
    results_list : list of dict
        List of dictionaries, each representing a WardRiskData.to_dict().

    Returns
    -------
    dict
        Summary containing statistics across all results.
    """
    if not results_list:
        return {
            "total_wards": 0,
            "avg_risk_score": 0.0,
            "confidence_distribution": {"high": 0, "medium": 0, "low": 0},
            "data_issues_total": 0,
        }

    total_wards = len(results_list)

    # Compute average risk score
    risk_scores = [
        r.get("risk_score", 0.0) for r in results_list if r.get("risk_score") is not None
    ]
    avg_risk_score = sum(risk_scores) / len(risk_scores) if risk_scores else 0.0

    # Count by confidence level
    conf_dist = {"high": 0, "medium": 0, "low": 0}
    for r in results_list:
        conf = r.get("confidence", "low")
        if conf in conf_dist:
            conf_dist[conf] += 1

    # Count total data issues (quality flags)
    data_issues = 0
    for r in results_list:
        flags = r.get("quality_flags", [])
        if isinstance(flags, list):
            data_issues += len(flags)

    return {
        "total_wards": total_wards,
        "avg_risk_score": avg_risk_score,
        "confidence_distribution": conf_dist,
        "data_issues_total": data_issues,
    }