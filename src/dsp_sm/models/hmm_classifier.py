"""Class-conditional Gaussian HMM classifier for LPC sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED, LABEL_HEALTHY, LABEL_PARKINSON
from dsp_sm.training.sequences import SequenceRecord


@dataclass(frozen=True)
class HMMFitSummary:
    """Training summary for a class-conditional HMM bank."""

    labels: tuple[int, ...]
    sequence_counts: dict[int, int]
    frame_counts: dict[int, int]
    n_features: int


@dataclass
class GaussianHMMClassifier:
    """Train one Gaussian HMM per class and classify by log-likelihood."""

    n_components: int = 7
    covariance_type: str = "diag"
    n_iter: int = 100
    random_state: int = DEFAULT_RANDOM_SEED
    min_covar: float = 1e-3
    models_: dict[int, Any] = field(default_factory=dict, init=False)
    labels_: tuple[int, ...] = field(default=(), init=False)
    n_features_: int | None = field(default=None, init=False)

    def fit(self, records: Iterable[SequenceRecord]) -> HMMFitSummary:
        """Fit one HMM for each label in the provided sequence records."""

        hmm = _require_hmmlearn()
        grouped = _group_non_empty(records)
        if len(grouped) < 2:
            raise ValueError("At least two classes are required to train HMMs")

        models: dict[int, Any] = {}
        sequence_counts: dict[int, int] = {}
        frame_counts: dict[int, int] = {}
        feature_dims: set[int] = set()

        for label, label_records in grouped.items():
            matrices = [record.frames for record in label_records]
            feature_dims.update(matrix.shape[1] for matrix in matrices)
            X = np.vstack(matrices).astype(np.float64)
            lengths = [matrix.shape[0] for matrix in matrices]
            model = hmm.GaussianHMM(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                random_state=self.random_state,
                min_covar=self.min_covar,
            )
            model.fit(X, lengths)
            models[label] = model
            sequence_counts[label] = len(matrices)
            frame_counts[label] = int(X.shape[0])

        if len(feature_dims) != 1:
            raise ValueError(f"Inconsistent feature dimensions: {sorted(feature_dims)}")

        self.models_ = models
        self.labels_ = tuple(sorted(models))
        self.n_features_ = feature_dims.pop()
        return HMMFitSummary(
            labels=self.labels_,
            sequence_counts=sequence_counts,
            frame_counts=frame_counts,
            n_features=self.n_features_,
        )

    def score_matrix(self, records: Iterable[SequenceRecord]) -> np.ndarray:
        """Return per-record log-likelihoods with columns ordered by labels."""

        if not self.models_:
            raise RuntimeError("GaussianHMMClassifier must be fitted before scoring")

        record_list = tuple(records)
        scores = np.full(
            (len(record_list), len(self.labels_)),
            -np.inf,
            dtype=np.float64,
        )
        for row, record in enumerate(record_list):
            if not record.frames.size:
                continue
            for column, label in enumerate(self.labels_):
                scores[row, column] = float(self.models_[label].score(record.frames))
        return scores

    def predict(self, records: Iterable[SequenceRecord]) -> np.ndarray:
        """Predict integer class labels for records."""

        scores = self.score_matrix(records)
        best_columns = np.argmax(scores, axis=1)
        return np.asarray(
            [self.labels_[column] for column in best_columns],
            dtype=np.int64,
        )

    def decision_features(self, records: Iterable[SequenceRecord]) -> np.ndarray:
        """Return HMM likelihood features for downstream MLP fusion."""

        if set(self.labels_) != {LABEL_HEALTHY, LABEL_PARKINSON}:
            raise RuntimeError("Decision features require fitted HC and PD models")

        scores = self.score_matrix(records)
        label_to_column = {label: index for index, label in enumerate(self.labels_)}
        logp_hc = scores[:, label_to_column[LABEL_HEALTHY]]
        logp_pd = scores[:, label_to_column[LABEL_PARKINSON]]
        probabilities = softmax_rows(scores)
        p_pd = probabilities[:, label_to_column[LABEL_PARKINSON]]
        return np.column_stack((logp_hc, logp_pd, logp_pd - logp_hc, p_pd))


def decision_feature_names() -> list[str]:
    """Return HMM decision-feature column names."""

    return ["logP_HC", "logP_PD", "logP_diff", "p_PD"]


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """Compute row-wise softmax probabilities from log scores."""

    score_array = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(score_array)
    if not np.all(finite):
        score_array = np.where(finite, score_array, -1e300)

    shifted = score_array - np.max(score_array, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    totals = exp_scores.sum(axis=1, keepdims=True)
    return exp_scores / totals


def _group_non_empty(
    records: Iterable[SequenceRecord],
) -> dict[int, tuple[SequenceRecord, ...]]:
    grouped: dict[int, list[SequenceRecord]] = {}
    for record in records:
        if record.frames.size == 0:
            continue
        grouped.setdefault(record.label, []).append(record)
    return {label: tuple(label_records) for label, label_records in grouped.items()}


def _require_hmmlearn() -> Any:
    try:
        from hmmlearn import hmm
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            "hmmlearn is required for GaussianHMMClassifier. "
            "Install the optional HMM dependencies first."
        ) from exc
    return hmm
