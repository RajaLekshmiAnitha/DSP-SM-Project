"""Optional TensorFlow/Keras RNN classifier for LPC sequences."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dsp_sm.config import DEFAULT_RANDOM_SEED


@dataclass(frozen=True)
class RNNFitSummary:
    """Training summary for a fitted Keras RNN."""

    input_shape: tuple[int, int]
    rnn_type: str
    units: int
    dense_units: int
    dropout: float
    epochs: int
    batch_size: int
    history: dict[str, list[float]]


@dataclass
class KerasRNNClassifier:
    """Binary LSTM/GRU classifier with lazy TensorFlow loading."""

    rnn_type: str = "lstm"
    units: int = 16
    dense_units: int = 8
    dropout: float = 0.2
    learning_rate: float = 0.001
    random_state: int = DEFAULT_RANDOM_SEED
    model_: Any | None = field(default=None, init=False)

    def fit(
        self,
        X: object,
        y: object,
        epochs: int = 30,
        batch_size: int = 8,
        validation_split: float = 0.2,
    ) -> RNNFitSummary:
        """Fit the RNN on padded `(records, frames, features)` tensors."""

        tf = _require_tensorflow()
        features = _validate_sequence_tensor(X)
        labels = np.asarray(y, dtype=np.float32)
        if labels.ndim != 1 or labels.size != features.shape[0]:
            raise ValueError("Labels must be a 1-D array aligned with feature rows")

        tf.keras.utils.set_random_seed(self.random_state)
        model = self.build_model(features.shape[1:], tf=tf)
        history = model.fit(
            features,
            labels,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0,
        )
        self.model_ = model
        return RNNFitSummary(
            input_shape=(int(features.shape[1]), int(features.shape[2])),
            rnn_type=self.rnn_type,
            units=self.units,
            dense_units=self.dense_units,
            dropout=self.dropout,
            epochs=epochs,
            batch_size=batch_size,
            history=_serialize_history(history.history),
        )

    def build_model(self, input_shape: tuple[int, int], tf: Any | None = None) -> Any:
        """Build and compile the Keras model."""

        tensorflow = tf or _require_tensorflow()
        rnn_layer = _rnn_layer(
            tensorflow,
            self.rnn_type,
            units=self.units,
        )
        model = tensorflow.keras.Sequential(
            [
                tensorflow.keras.layers.Input(shape=input_shape),
                tensorflow.keras.layers.Masking(mask_value=0.0),
                rnn_layer,
                tensorflow.keras.layers.Dropout(self.dropout),
                tensorflow.keras.layers.Dense(self.dense_units, activation="relu"),
                tensorflow.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        optimizer = tensorflow.keras.optimizers.Adam(
            learning_rate=self.learning_rate,
        )
        model.compile(
            optimizer=optimizer,
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def predict_proba(self, X: object) -> np.ndarray:
        """Return two-column class probabilities."""

        model = self._require_fitted()
        features = _validate_sequence_tensor(X)
        positive = np.asarray(model.predict(features, verbose=0), dtype=np.float64)
        positive = positive.reshape(-1)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: object, threshold: float = 0.5) -> np.ndarray:
        """Predict integer class labels for sequence tensors."""

        probabilities = self.predict_proba(X)
        return (probabilities[:, 1] >= threshold).astype(np.int64)

    def _require_fitted(self) -> Any:
        if self.model_ is None:
            raise RuntimeError("KerasRNNClassifier must be fitted first")
        return self.model_


def tensorflow_backend_status() -> dict[str, object]:
    """Return serializable TensorFlow availability metadata."""

    try:
        tf = _require_tensorflow()
    except RuntimeError as exc:
        return {
            "available": False,
            "version": None,
            "reason": str(exc),
        }
    return {
        "available": True,
        "version": str(tf.__version__),
        "reason": None,
    }


def _rnn_layer(tf: Any, rnn_type: str, units: int) -> Any:
    normalized = rnn_type.lower()
    if normalized == "lstm":
        return tf.keras.layers.LSTM(units)
    if normalized == "gru":
        return tf.keras.layers.GRU(units)
    raise ValueError(f"Unsupported RNN type: {rnn_type}")


def _validate_sequence_tensor(X: object) -> np.ndarray:
    values = np.asarray(X, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("RNN features must be a 3-D sequence tensor")
    if values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2] == 0:
        raise ValueError("RNN feature tensor dimensions must be non-empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("RNN feature tensor contains non-finite values")
    return values


def _serialize_history(history: dict[str, list[object]]) -> dict[str, list[float]]:
    return {
        key: [float(value) for value in values]
        for key, values in history.items()
    }


def _require_tensorflow() -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "TensorFlow is required for KerasRNNClassifier. "
            "Install the optional neural dependencies first."
        ) from exc
    return tf
