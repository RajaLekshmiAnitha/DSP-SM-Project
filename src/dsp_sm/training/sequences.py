"""Utilities for loading and splitting frame-level sequence features."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED, LABEL_HEALTHY, LABEL_PARKINSON

FOLDER_LABELS = {
    "HC_AH": LABEL_HEALTHY,
    "PD_AH": LABEL_PARKINSON,
}


@dataclass(frozen=True)
class SequenceRecord:
    """One utterance represented by a variable-length feature matrix."""

    sample_id: str
    label: int
    folder: str
    path: Path
    frames: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.frames.shape[1])


@dataclass(frozen=True)
class SequenceSplit:
    """Train/test records produced by a stratified file-level split."""

    train: tuple[SequenceRecord, ...]
    test: tuple[SequenceRecord, ...]


def load_feature_matrix(path: Path | str) -> np.ndarray:
    """Load a CSV feature matrix and normalize one-row files to 2-D."""

    matrix = np.loadtxt(Path(path), delimiter=",", dtype=np.float32)
    if matrix.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix.astype(np.float32, copy=False)


def load_lpc_sequence_records(feature_root: Path | str) -> tuple[SequenceRecord, ...]:
    """Load generated LPC CSV matrices from `HC_AH` and `PD_AH` folders."""

    root = Path(feature_root)
    records: list[SequenceRecord] = []
    for folder, label in FOLDER_LABELS.items():
        for csv_path in sorted((root / folder).glob("*.csv")):
            matrix = load_feature_matrix(csv_path)
            if matrix.ndim != 2:
                raise ValueError(f"Feature matrix must be 2-D: {csv_path}")
            records.append(
                SequenceRecord(
                    sample_id=csv_path.stem,
                    label=label,
                    folder=folder,
                    path=csv_path,
                    frames=matrix,
                )
            )
    return tuple(records)


def labels_for(records: Iterable[SequenceRecord]) -> np.ndarray:
    """Return integer labels for records."""

    return np.asarray([record.label for record in records], dtype=np.int64)


def stratified_split(
    records: tuple[SequenceRecord, ...],
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> SequenceSplit:
    """Split utterances by file while preserving class proportions."""

    if not records:
        raise ValueError("Cannot split an empty sequence record collection")

    from sklearn.model_selection import train_test_split

    indices = np.arange(len(records))
    labels = labels_for(records)
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    return SequenceSplit(
        train=tuple(records[int(index)] for index in train_indices),
        test=tuple(records[int(index)] for index in test_indices),
    )


def fit_frame_scaler(records: Iterable[SequenceRecord]) -> object:
    """Fit a StandardScaler on training frames only."""

    from sklearn.preprocessing import StandardScaler

    matrices = [record.frames for record in records if record.frames.size]
    if not matrices:
        raise ValueError("Cannot fit scaler without any frames")
    return StandardScaler().fit(np.vstack(matrices))


def transform_records(
    records: Iterable[SequenceRecord],
    scaler: object,
) -> tuple[SequenceRecord, ...]:
    """Transform each record's frame matrix with a fitted scaler."""

    transformed: list[SequenceRecord] = []
    for record in records:
        frames = record.frames
        if frames.size:
            frames = scaler.transform(frames).astype(np.float32)
        transformed.append(replace(record, frames=frames))
    return tuple(transformed)


def validate_consistent_feature_dim(records: Iterable[SequenceRecord]) -> int:
    """Return the common feature dimension or raise on mismatch."""

    dimensions = {record.n_features for record in records if record.frames.size}
    if not dimensions:
        raise ValueError("No non-empty feature matrices found")
    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent feature dimensions: {sorted(dimensions)}")
    return dimensions.pop()

