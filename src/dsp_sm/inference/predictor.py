"""Prediction helpers for trained DSP-SM model artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsp_sm.audio.io import load_waveform
from dsp_sm.audio.preprocessing import preprocess_signal
from dsp_sm.config import LABEL_NAMES
from dsp_sm.features.combined import combined_feature_names, extract_combined_features


@dataclass(frozen=True)
class PredictionResult:
    """Serializable result for one binary voice classification prediction."""

    sample_id: str
    predicted_label: int
    predicted_name: str
    probabilities: dict[str, float]
    feature_set: str
    model_path: Path

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return {
            "sample_id": self.sample_id,
            "predicted_label": self.predicted_label,
            "predicted_name": self.predicted_name,
            "probabilities": self.probabilities,
            "feature_set": self.feature_set,
            "model_path": str(self.model_path),
        }


@dataclass
class ModelArtifactPredictor:
    """Predict with a saved scaler and classifier artifact."""

    classifier: Any
    scaler: Any
    feature_names: tuple[str, ...]
    feature_set: str
    model_path: Path

    @classmethod
    def from_path(cls, model_path: Path | str) -> "ModelArtifactPredictor":
        """Load a joblib model artifact produced by training scripts."""

        import joblib

        path = Path(model_path)
        payload = joblib.load(path)
        return cls(
            classifier=payload["classifier"],
            scaler=payload["scaler"],
            feature_names=tuple(payload["feature_names"]),
            feature_set=str(payload["feature_set"]),
            model_path=path,
        )

    def predict_features(
        self,
        features: object,
        sample_id: str = "",
    ) -> PredictionResult:
        """Predict from a single fixed-width feature vector."""

        vector = np.asarray(features, dtype=np.float32)
        if vector.ndim != 1:
            raise ValueError("predict_features expects a single 1-D feature vector")
        if vector.shape[0] != len(self.feature_names):
            raise ValueError(
                "Feature vector length does not match artifact schema: "
                f"{vector.shape[0]} != {len(self.feature_names)}"
            )

        scaled = self.scaler.transform(vector.reshape(1, -1))
        label = int(self.classifier.predict(scaled)[0])
        probabilities = self.classifier.predict_proba(scaled)[0]
        probability_map = {
            LABEL_NAMES.get(index, str(index)): float(value)
            for index, value in enumerate(probabilities)
        }
        return PredictionResult(
            sample_id=sample_id,
            predicted_label=label,
            predicted_name=LABEL_NAMES.get(label, str(label)),
            probabilities=probability_map,
            feature_set=self.feature_set,
            model_path=self.model_path,
        )

    def predict_audio(
        self,
        audio_path: Path | str,
        preprocess: bool = True,
    ) -> PredictionResult:
        """Extract combined features from an audio file and predict its label."""

        if self.feature_set != "combined":
            raise ValueError("Audio prediction currently requires a combined model")
        expected_names = tuple(combined_feature_names())
        if self.feature_names != expected_names:
            raise ValueError("Combined model artifact feature schema is not supported")

        path = Path(audio_path)
        samples, sample_rate_hz = load_waveform(path)
        signal = samples
        if preprocess:
            signal, _ = preprocess_signal(samples, sample_rate_hz)
        features = extract_combined_features(signal, sample_rate_hz)
        return self.predict_features(features, sample_id=path.stem)


def predict_audio_file(
    audio_path: Path | str,
    model_path: Path | str = Path("models/mlp_combined_8.joblib"),
    preprocess: bool = True,
) -> PredictionResult:
    """Load a model artifact and predict one audio file."""

    predictor = ModelArtifactPredictor.from_path(model_path)
    return predictor.predict_audio(audio_path, preprocess=preprocess)
