"""Audit generated LPC feature CSV matrices."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from dsp_sm.features.lpc import lpc_feature_names


def matrix_shape(path: Path) -> tuple[int, int]:
    rows = 0
    columns = 0
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            rows += 1
            columns = columns or len(row)
            if len(row) != columns:
                raise ValueError(f"Inconsistent row width in {path}")
    return rows, columns


def audit_lpc_directory(root: Path, expected_dim: int = 30) -> dict[str, object]:
    csv_paths = sorted(root.glob("*/*.csv"))
    shapes = [matrix_shape(path) for path in csv_paths]
    columns = Counter(shape[1] for shape in shapes)
    frame_counts = [shape[0] for shape in shapes]
    mismatched = tuple(
        str(path)
        for path, shape in zip(csv_paths, shapes, strict=True)
        if shape[1] != expected_dim
    )

    return {
        "csv_files": len(csv_paths),
        "feature_dim": expected_dim,
        "column_counts": dict(columns),
        "mismatched_files": mismatched,
        "min_frames": min(frame_counts) if frame_counts else 0,
        "max_frames": max(frame_counts) if frame_counts else 0,
        "empty_matrices": sum(1 for count in frame_counts if count == 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/lpc_features"),
        help="Directory containing generated LPC CSV folders.",
    )
    args = parser.parse_args()

    expected_dim = len(lpc_feature_names())
    audit = audit_lpc_directory(args.feature_root, expected_dim=expected_dim)
    for key, value in audit.items():
        print(f"{key}={value}")

    if audit["mismatched_files"] or audit["empty_matrices"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
