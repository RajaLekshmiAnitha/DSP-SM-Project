"""Utilities for loading and splitting utterance-level feature tables."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED

WIDE_METADATA_COLUMNS = ("sample_id", "folder", "label")
DECISION_METADATA_COLUMNS = ("split", "sample_id", "label")


@dataclass(frozen=True)
class TabularDataset:
    """One fixed-width feature matrix with labels and sample identifiers."""

    sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: np.ndarray
    labels: np.ndarray
    splits: tuple[str, ...] | None = None

    @property
    def n_records(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])


@dataclass(frozen=True)
class TabularSplit:
    """Train/test split for fixed-width feature tables."""

    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def load_wide_feature_table(
    path: Path | str,
    metadata_columns: Sequence[str] = WIDE_METADATA_COLUMNS,
) -> TabularDataset:
    """Load a wide CSV table such as the 128-D combined feature export."""

    rows, fieldnames = _read_dict_rows(path)
    feature_names = tuple(name for name in fieldnames if name not in metadata_columns)
    sample_ids, labels, features = _rows_to_arrays(rows, feature_names)
    dataset = TabularDataset(
        sample_ids=sample_ids,
        feature_names=feature_names,
        features=features,
        labels=labels,
    )
    validate_tabular_dataset(dataset)
    return dataset


def load_decision_feature_table(path: Path | str) -> TabularDataset:
    """Load a split-aware HMM/GMM decision-feature CSV."""

    rows, fieldnames = _read_dict_rows(path)
    feature_names = tuple(
        name for name in fieldnames if name not in DECISION_METADATA_COLUMNS
    )
    sample_ids, labels, features = _rows_to_arrays(rows, feature_names)
    splits = tuple(row["split"] for row in rows)
    dataset = TabularDataset(
        sample_ids=sample_ids,
        feature_names=feature_names,
        features=features,
        labels=labels,
        splits=splits,
    )
    validate_tabular_dataset(dataset)
    return dataset


def load_split_assignments(path: Path | str) -> dict[str, str]:
    """Read sample-id split assignments from a decision-feature CSV."""

    rows, _ = _read_dict_rows(path)
    assignments: dict[str, str] = {}
    for row in rows:
        sample_id = row["sample_id"]
        split = row["split"]
        previous = assignments.get(sample_id)
        if previous is not None and previous != split:
            raise ValueError(f"Conflicting split assignment for {sample_id}")
        assignments[sample_id] = split
    return assignments


def apply_split_assignments(
    dataset: TabularDataset,
    assignments: dict[str, str],
) -> TabularDataset:
    """Attach externally generated train/test assignments to a dataset."""

    missing = [
        sample_id for sample_id in dataset.sample_ids if sample_id not in assignments
    ]
    if missing:
        raise ValueError(f"Missing split assignments for {len(missing)} samples")
    splits = tuple(assignments[sample_id] for sample_id in dataset.sample_ids)
    updated = replace(dataset, splits=splits)
    validate_tabular_dataset(updated)
    return updated


def merge_datasets_on_sample_id(
    datasets: Iterable[TabularDataset],
) -> TabularDataset:
    """Concatenate feature matrices by matching sample identifiers."""

    dataset_list = tuple(datasets)
    if not dataset_list:
        raise ValueError("At least one dataset is required for merging")

    base = dataset_list[0]
    lookups = [_dataset_lookup(dataset) for dataset in dataset_list]
    feature_names: list[str] = []
    for dataset in dataset_list:
        feature_names.extend(dataset.feature_names)

    merged_rows = []
    merged_labels = []
    merged_splits: list[str | None] = []
    for sample_id in base.sample_ids:
        row_parts = []
        labels = set()
        split_values = []
        for dataset, lookup in zip(dataset_list, lookups, strict=True):
            index = lookup[sample_id]
            row_parts.append(dataset.features[index])
            labels.add(int(dataset.labels[index]))
            if dataset.splits is not None:
                split_values.append(dataset.splits[index])

        if len(labels) != 1:
            raise ValueError(f"Label mismatch while merging sample {sample_id}")
        if len(set(split_values)) > 1:
            raise ValueError(f"Split mismatch while merging sample {sample_id}")

        merged_rows.append(np.concatenate(row_parts))
        merged_labels.append(labels.pop())
        merged_splits.append(split_values[0] if split_values else None)

    splits = (
        tuple(str(split) for split in merged_splits)
        if any(split is not None for split in merged_splits)
        else None
    )
    merged = TabularDataset(
        sample_ids=base.sample_ids,
        feature_names=tuple(feature_names),
        features=np.vstack(merged_rows).astype(np.float32),
        labels=np.asarray(merged_labels, dtype=np.int64),
        splits=splits,
    )
    validate_tabular_dataset(merged)
    return merged


def split_tabular_dataset(
    dataset: TabularDataset,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> TabularSplit:
    """Create a train/test split, using stored split labels when available."""

    validate_tabular_dataset(dataset)
    if dataset.splits is None:
        from sklearn.model_selection import train_test_split

        indices = np.arange(dataset.n_records)
        train_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            random_state=random_state,
            stratify=dataset.labels,
        )
    else:
        train_indices = np.asarray(
            [index for index, split in enumerate(dataset.splits) if split == "train"]
        )
        test_indices = np.asarray(
            [index for index, split in enumerate(dataset.splits) if split == "test"]
        )

    if train_indices.size == 0 or test_indices.size == 0:
        raise ValueError("Both train and test splits must contain records")

    return TabularSplit(
        train_ids=tuple(dataset.sample_ids[int(index)] for index in train_indices),
        test_ids=tuple(dataset.sample_ids[int(index)] for index in test_indices),
        X_train=dataset.features[train_indices],
        X_test=dataset.features[test_indices],
        y_train=dataset.labels[train_indices],
        y_test=dataset.labels[test_indices],
    )


def validate_tabular_dataset(dataset: TabularDataset) -> None:
    """Validate shape consistency and numeric health of a tabular dataset."""

    if dataset.features.ndim != 2:
        raise ValueError("Tabular features must be a 2-D matrix")
    if dataset.n_records != len(dataset.sample_ids):
        raise ValueError("Sample ID count does not match feature rows")
    if dataset.n_records != dataset.labels.size:
        raise ValueError("Label count does not match feature rows")
    if dataset.n_features != len(dataset.feature_names):
        raise ValueError("Feature-name count does not match feature columns")
    if dataset.splits is not None and dataset.n_records != len(dataset.splits):
        raise ValueError("Split count does not match feature rows")
    if not np.all(np.isfinite(dataset.features)):
        raise ValueError("Tabular features contain non-finite values")


def _read_dict_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    table_path = Path(path)
    with table_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing CSV header: {table_path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV table is empty: {table_path}")
    return rows, list(reader.fieldnames)


def _rows_to_arrays(
    rows: Sequence[dict[str, str]],
    feature_names: Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    sample_ids = tuple(row["sample_id"] for row in rows)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    features = np.asarray(
        [[float(row[name]) for name in feature_names] for row in rows],
        dtype=np.float32,
    )
    return sample_ids, labels, features


def _dataset_lookup(dataset: TabularDataset) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for index, sample_id in enumerate(dataset.sample_ids):
        if sample_id in lookup:
            raise ValueError(f"Duplicate sample ID in dataset: {sample_id}")
        lookup[sample_id] = index
    return lookup
