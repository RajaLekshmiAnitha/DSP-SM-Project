"""Scikit-learn MLP classifier wrapper for tabular acoustic features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED


@dataclass(frozen=True)
class MLPFitSummary:
    """Training summary for one fitted tabular MLP."""

    classes: tuple[int, ...]
    train_records: int
    n_features: int
    hidden_layer_sizes: tuple[int, ...]
    n_iter: int
    loss: float


@dataclass
class SklearnMLPClassifier:
    """Thin wrapper around `sklearn.neural_network.MLPClassifier`."""

    hidden_layer_sizes: tuple[int, ...] = (16,)
    activation: str = "relu"
    solver: str = "adam"
    alpha: float = 0.0001
    learning_rate_init: float = 0.001
    max_iter: int = 500
    random_state: int = DEFAULT_RANDOM_SEED
    model_: Any | None = field(default=None, init=False)

    def fit(self, X: object, y: Iterable[int]) -> MLPFitSummary:
        """Fit the MLP on a fixed-width feature matrix."""

        mlp_classifier = _require_mlp_classifier()
        features = np.asarray(X, dtype=np.float64)
        labels = np.asarray(list(y), dtype=np.int64)
        if features.ndim != 2:
            raise ValueError("MLP features must be a 2-D matrix")
        if features.shape[0] != labels.size:
            raise ValueError("Feature rows and labels must have the same length")

        model = mlp_classifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            solver=self.solver,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        model.fit(features, labels)
        self.model_ = model
        return MLPFitSummary(
            classes=tuple(int(label) for label in model.classes_),
            train_records=int(features.shape[0]),
            n_features=int(features.shape[1]),
            hidden_layer_sizes=tuple(self.hidden_layer_sizes),
            n_iter=int(model.n_iter_),
            loss=float(model.loss_),
        )

    def predict(self, X: object) -> np.ndarray:
        """Predict integer class labels for feature rows."""

        model = self._require_fitted()
        features = np.asarray(X, dtype=np.float64)
        return np.asarray(model.predict(features), dtype=np.int64)

    def predict_proba(self, X: object) -> np.ndarray:
        """Predict class probabilities for feature rows."""

        model = self._require_fitted()
        features = np.asarray(X, dtype=np.float64)
        return np.asarray(model.predict_proba(features), dtype=np.float64)

    def _require_fitted(self) -> Any:
        if self.model_ is None:
            raise RuntimeError("SklearnMLPClassifier must be fitted first")
        return self.model_


def parse_hidden_layers(spec: str) -> tuple[int, ...]:
    """Parse a hidden-layer specification such as `16` or `32,16`."""

    pieces = tuple(piece.strip() for piece in spec.split(",") if piece.strip())
    if not pieces:
        raise ValueError("At least one hidden layer size is required")

    layers = tuple(int(piece) for piece in pieces)
    if any(size <= 0 for size in layers):
        raise ValueError("Hidden layer sizes must be positive")
    return layers


def hidden_layer_spec(hidden_layer_sizes: Iterable[int]) -> str:
    """Return a stable string representation for hidden layers."""

    return ",".join(str(int(size)) for size in hidden_layer_sizes)


def _require_mlp_classifier() -> Any:
    try:
        from sklearn.neural_network import MLPClassifier
    except ImportError as exc:  # pragma: no cover - project dependency
        raise RuntimeError("scikit-learn is required for SklearnMLPClassifier") from exc
    return MLPClassifier
