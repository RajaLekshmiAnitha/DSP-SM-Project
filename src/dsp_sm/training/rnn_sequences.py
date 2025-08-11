"""RNN-ready sequence preparation for LPC frame matrices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED
from dsp_sm.training.sequences import (
    SequenceRecord,
    fit_frame_scaler,
    labels_for,
    load_lpc_sequence_records,
    stratified_split,
    transform_records,
    validate_consistent_feature_dim,
)


@dataclass(frozen=True)
class PaddedSequenceBatch:
    """Fixed-width tensor plus labels and original sequence lengths."""

    sample_ids: tuple[str, ...]
    values: np.ndarray
    lengths: np.ndarray
    labels: np.ndarray

    @property
    def n_records(self) -> int:
        return int(self.values.shape[0])

    @property
    def max_frames(self) -> int:
        return int(self.values.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.values.shape[2])


@dataclass(frozen=True)
class RNNSequenceSplit:
    """Train/test tensors and preprocessing metadata for RNN training."""

    train: PaddedSequenceBatch
    test: PaddedSequenceBatch
    max_frames: int
    feature_dim: int
    scaler: object
    source_summary: dict[str, int | float]


def sequence_length_summary(
    records: Iterable[SequenceRecord],
) -> dict[str, int | float]:
    """Return basic frame-count metadata for sequence records."""

    record_tuple = tuple(records)
    lengths = np.asarray([record.n_frames for record in record_tuple], dtype=np.int64)
    feature_dim = validate_consistent_feature_dim(record_tuple)
    return {
        "records": len(record_tuple),
        "feature_dim": feature_dim,
        "min_frames": int(np.min(lengths)) if lengths.size else 0,
        "max_frames": int(np.max(lengths)) if lengths.size else 0,
        "median_frames": float(np.median(lengths)) if lengths.size else 0.0,
        "empty_sequences": int(np.sum(lengths == 0)) if lengths.size else 0,
    }


def pad_sequence_records(
    records: Iterable[SequenceRecord],
    max_frames: int | None = None,
    padding_value: float = 0.0,
) -> PaddedSequenceBatch:
    """Pad or truncate variable-length frame matrices into one 3-D tensor."""

    record_tuple = tuple(records)
    if not record_tuple:
        raise ValueError("Cannot pad an empty record collection")

    feature_dim = validate_consistent_feature_dim(record_tuple)
    resolved_max_frames = max_frames
    if resolved_max_frames is None:
        resolved_max_frames = max(record.n_frames for record in record_tuple)
    if resolved_max_frames <= 0:
        raise ValueError("max_frames must be positive")

    values = np.full(
        (len(record_tuple), resolved_max_frames, feature_dim),
        padding_value,
        dtype=np.float32,
    )
    lengths = []
    for row, record in enumerate(record_tuple):
        length = min(record.n_frames, resolved_max_frames)
        lengths.append(length)
        if length:
            values[row, :length, :] = record.frames[:length]

    return PaddedSequenceBatch(
        sample_ids=tuple(record.sample_id for record in record_tuple),
        values=values,
        lengths=np.asarray(lengths, dtype=np.int64),
        labels=labels_for(record_tuple),
    )


def prepare_rnn_sequence_split(
    feature_root: Path | str,
    test_size: float = 0.2,
    random_state: int = DEFAULT_RANDOM_SEED,
    max_frames: int | None = None,
) -> RNNSequenceSplit:
    """Load, split, scale, and pad LPC sequences for an RNN."""

    records = load_lpc_sequence_records(feature_root)
    feature_dim = validate_consistent_feature_dim(records)
    source_summary = sequence_length_summary(records)
    split = stratified_split(records, test_size=test_size, random_state=random_state)

    scaler = fit_frame_scaler(split.train)
    train_records = transform_records(split.train, scaler)
    test_records = transform_records(split.test, scaler)
    resolved_max_frames = max_frames
    if resolved_max_frames is None:
        resolved_max_frames = max(record.n_frames for record in train_records)

    return RNNSequenceSplit(
        train=pad_sequence_records(train_records, max_frames=resolved_max_frames),
        test=pad_sequence_records(test_records, max_frames=resolved_max_frames),
        max_frames=resolved_max_frames,
        feature_dim=feature_dim,
        scaler=scaler,
        source_summary=source_summary,
    )
