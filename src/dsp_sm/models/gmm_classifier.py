"""Class-conditional Gaussian mixture classifier for LPC sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED, LABEL_HEALTHY, LABEL_PARKINSON
from dsp_sm.training.sequences import SequenceRecord


@dataclass(frozen=True)
class GMMFitSummary:
    """Training summary for a class-conditional GMM bank."""

    labels: tuple[int, ...]
    sequence_counts: dict[int, int]
    frame_counts: dict[int, int]
    n_features: int


@dataclass
class ClassConditionalGMMClassifier:
    """Train one Gaussian mixture per class and classify by frame likelihood."""

    n_components: int = 4
    covariance_type: str = "diag"
    max_iter: int = 200
    random_state: int = DEFAULT_RANDOM_SEED
    reg_covar: float = 1e-6
    models_: dict[int, Any] = field(default_factory=dict, init=False)
    labels_: tuple[int, ...] = field(default=(), init=False)
    n_features_: int | None = field(default=None, init=False)

    def fit(self, records: Iterable[SequenceRecord]) -> GMMFitSummary:
        """Fit one Gaussian mixture model for each label."""

        gaussian_mixture = _require_gaussian_mixture()
        grouped = _group_non_empty(records)
        if len(grouped) < 2:
            raise ValueError("At least two classes are required to train GMMs")

        models: dict[int, Any] = {}
        sequence_counts: dict[int, int] = {}
        frame_counts: dict[int, int] = {}
        feature_dims: set[int] = set()

        for label, label_records in grouped.items():
            matrices = [record.frames for record in label_records]
            feature_dims.update(matrix.shape[1] for matrix in matrices)
            X = np.vstack(matrices).astype(np.float64)
            if X.shape[0] < self.n_components:
                raise ValueError(
                    "GMM component count cannot exceed available frames for "
                    f"label {label}: {self.n_components} > {X.shape[0]}"
                )
            model = gaussian_mixture(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                max_iter=self.max_iter,
                random_state=self.random_state,
                reg_covar=self.reg_covar,
            )
            model.fit(X)
            models[label] = model
            sequence_counts[label] = len(matrices)
            frame_counts[label] = int(X.shape[0])

        if len(feature_dims) != 1:
            raise ValueError(f"Inconsistent feature dimensions: {sorted(feature_dims)}")

        self.models_ = models
        self.labels_ = tuple(sorted(models))
        self.n_features_ = feature_dims.pop()
        return GMMFitSummary(
            labels=self.labels_,
            sequence_counts=sequence_counts,
            frame_counts=frame_counts,
            n_features=self.n_features_,
        )

    def score_matrix(self, records: Iterable[SequenceRecord]) -> np.ndarray:
        """Return per-record average log-likelihoods by class."""

        if not self.models_:
            raise RuntimeError("ClassConditionalGMMClassifier must be fitted first")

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
        """Return GMM likelihood features for downstream MLP fusion."""

        if set(self.labels_) != {LABEL_HEALTHY, LABEL_PARKINSON}:
            raise RuntimeError("Decision features require fitted HC and PD models")

        scores = self.score_matrix(records)
        label_to_column = {label: index for index, label in enumerate(self.labels_)}
        logp_hc = scores[:, label_to_column[LABEL_HEALTHY]]
        logp_pd = scores[:, label_to_column[LABEL_PARKINSON]]
        return np.column_stack((logp_hc, logp_pd, logp_pd - logp_hc))


def decision_feature_names() -> list[str]:
    """Return GMM decision-feature column names."""

    return ["gmm_logP_HC", "gmm_logP_PD", "gmm_logP_diff"]


def _group_non_empty(
    records: Iterable[SequenceRecord],
) -> dict[int, tuple[SequenceRecord, ...]]:
    grouped: dict[int, list[SequenceRecord]] = {}
    for record in records:
        if record.frames.size == 0:
            continue
        grouped.setdefault(record.label, []).append(record)
    return {label: tuple(label_records) for label, label_records in grouped.items()}


def _require_gaussian_mixture() -> Any:
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError as exc:  # pragma: no cover - project dependency
        raise RuntimeError(
            "scikit-learn is required for ClassConditionalGMMClassifier."
        ) from exc
    return GaussianMixture
