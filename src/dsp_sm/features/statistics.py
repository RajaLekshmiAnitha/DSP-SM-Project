"""Statistical helpers for frame and tabular acoustic features."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

MATRIX_STATISTICS = ("mean", "std", "min", "max")
EXPANDED_MATRIX_STATISTICS = (
    "mean",
    "std",
    "median",
    "q25",
    "q75",
    "iqr",
    "min",
    "max",
)


def matrix_statistic_names(
    feature_names: Sequence[str],
    statistics: Sequence[str] = MATRIX_STATISTICS,
) -> list[str]:
    """Return flattened matrix-statistic feature names."""

    return [f"{name}_{statistic}" for name in feature_names for statistic in statistics]


def summarize_feature_matrix(
    matrix: object,
    statistics: Sequence[str] = MATRIX_STATISTICS,
    empty_value: float = 0.0,
) -> np.ndarray:
    """Summarize a frame-feature matrix into one fixed-length vector."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("summarize_feature_matrix expects a 2-D matrix")
    if not values.size:
        return np.full(values.shape[1] * len(statistics), empty_value, dtype=np.float32)

    columns = []
    for column in range(values.shape[1]):
        series = values[:, column]
        for statistic in statistics:
            columns.append(_statistic_value(series, statistic))
    return np.asarray(columns, dtype=np.float32)


def class_counts(labels: Iterable[int]) -> dict[int, int]:
    """Return integer label counts as a regular dictionary."""

    counts: dict[int, int] = {}
    for label in labels:
        counts[int(label)] = counts.get(int(label), 0) + 1
    return counts


def rank_feature_separation(
    features: object,
    labels: object,
    feature_names: Sequence[str],
    negative_label: int = 0,
    positive_label: int = 1,
) -> list[dict[str, float | str]]:
    """Rank features by absolute standardized mean difference between classes."""

    feature_array = np.asarray(features, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.int64)
    if feature_array.ndim != 2:
        raise ValueError("features must be a 2-D array")
    if feature_array.shape[0] != label_array.size:
        raise ValueError("Feature rows and labels must have the same length")
    if feature_array.shape[1] != len(feature_names):
        raise ValueError("Feature-name count must match feature columns")

    negative = feature_array[label_array == negative_label]
    positive = feature_array[label_array == positive_label]
    if negative.size == 0 or positive.size == 0:
        raise ValueError("Both classes are required for feature ranking")

    rankings = []
    for index, name in enumerate(feature_names):
        negative_values = negative[:, index]
        positive_values = positive[:, index]
        negative_mean = float(np.mean(negative_values))
        positive_mean = float(np.mean(positive_values))
        negative_var = float(np.var(negative_values, ddof=1))
        positive_var = float(np.var(positive_values, ddof=1))
        pooled = np.sqrt((negative_var + positive_var) / 2.0)
        effect_size = 0.0 if pooled == 0.0 else (positive_mean - negative_mean) / pooled
        rankings.append(
            {
                "feature": str(name),
                "healthy_mean": negative_mean,
                "parkinson_mean": positive_mean,
                "mean_difference": positive_mean - negative_mean,
                "standardized_mean_difference": float(effect_size),
                "abs_standardized_mean_difference": float(abs(effect_size)),
            }
        )

    return sorted(
        rankings,
        key=lambda row: row["abs_standardized_mean_difference"],
        reverse=True,
    )


def _statistic_value(values: np.ndarray, statistic: str) -> float:
    if statistic == "mean":
        return float(np.mean(values))
    if statistic == "std":
        return float(np.std(values, ddof=0))
    if statistic == "median":
        return float(np.median(values))
    if statistic == "q25":
        return float(np.quantile(values, 0.25))
    if statistic == "q75":
        return float(np.quantile(values, 0.75))
    if statistic == "iqr":
        return float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
    if statistic == "min":
        return float(np.min(values))
    if statistic == "max":
        return float(np.max(values))
    raise ValueError(f"Unsupported statistic: {statistic}")
