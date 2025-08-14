"""Prediction interfaces for trained artifacts."""

from dsp_sm.inference.predictor import (
    ModelArtifactPredictor,
    PredictionResult,
    predict_audio_file,
)

__all__ = [
    "ModelArtifactPredictor",
    "PredictionResult",
    "predict_audio_file",
]
