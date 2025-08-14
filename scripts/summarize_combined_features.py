"""Summarize and rank compact combined acoustic features."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from dsp_sm.config import LABEL_NAMES
from dsp_sm.features.statistics import class_counts, rank_feature_separation

METADATA_COLUMNS = ("sample_id", "folder", "label")


def summarize_combined_table(
    input_csv: Path,
    output_json: Path,
    ranking_csv: Path,
    top_n: int = 10,
) -> dict[str, Any]:
    """Write class-balance, validity, and separation summaries."""

    sample_ids, labels, feature_names, features = read_combined_table(input_csv)
    missing_values = int(np.isnan(features).sum())
    finite_values = int(np.isfinite(features).sum())
    rankings = rank_feature_separation(features, labels, feature_names)
    top_features = rankings[:top_n]

    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_csv": str(input_csv),
        "records": len(sample_ids),
        "feature_dim": len(feature_names),
        "class_counts": {
            LABEL_NAMES.get(label, str(label)): count
            for label, count in class_counts(labels).items()
        },
        "missing_values": missing_values,
        "finite_values": finite_values,
        "top_features": top_features,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    ranking_csv.parent.mkdir(parents=True, exist_ok=True)
    with ranking_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "feature",
            "healthy_mean",
            "parkinson_mean",
            "mean_difference",
            "standardized_mean_difference",
            "abs_standardized_mean_difference",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rankings)

    return payload


def read_combined_table(
    input_csv: Path,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Read the combined feature CSV into metadata and numeric arrays."""

    with input_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {input_csv}")
        feature_names = [
            name for name in reader.fieldnames if name not in METADATA_COLUMNS
        ]
        sample_ids: list[str] = []
        labels: list[int] = []
        rows: list[list[float]] = []
        for row in reader:
            sample_ids.append(row["sample_id"])
            labels.append(int(row["label"]))
            rows.append([float(row[name]) for name in feature_names])

    if not rows:
        raise ValueError(f"Combined feature table is empty: {input_csv}")
    return (
        sample_ids,
        np.asarray(labels, dtype=np.int64),
        feature_names,
        np.asarray(rows, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/processed/combined_features.csv"),
        help="Path to the generated combined feature table.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/results/combined_feature_summary.json"),
        help="Path for the summary JSON report.",
    )
    parser.add_argument(
        "--ranking-csv",
        type=Path,
        default=Path("reports/results/combined_feature_rankings.csv"),
        help="Path for the full feature-separation ranking.",
    )
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    payload = summarize_combined_table(
        input_csv=args.input_csv,
        output_json=args.output_json,
        ranking_csv=args.ranking_csv,
        top_n=args.top_n,
    )
    print(f"records={payload['records']}")
    print(f"feature_dim={payload['feature_dim']}")
    print(f"class_counts={payload['class_counts']}")
    print(f"missing_values={payload['missing_values']}")
    print("top_features=")
    for row in payload["top_features"]:
        print(
            f"  {row['feature']}: "
            f"smd={row['standardized_mean_difference']:.4f}"
        )


if __name__ == "__main__":
    main()
