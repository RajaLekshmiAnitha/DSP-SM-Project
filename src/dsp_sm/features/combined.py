"""Combined utterance-level acoustic features."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from dsp_sm.config import AudioSettings, LpcSettings
from dsp_sm.features.lpc import extract_lpc_frames, lpc_feature_names
from dsp_sm.features.statistics import MATRIX_STATISTICS, matrix_statistic_names
from dsp_sm.features.statistics import summarize_feature_matrix

SIGNAL_DESCRIPTOR_NAMES = (
    "duration_seconds",
    "rms_amplitude",
    "zero_crossing_rate",
    "peak_amplitude",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_rolloff_85_hz",
    "spectral_flatness",
)


def signal_descriptor_names() -> list[str]:
    """Return signal-level descriptor names."""

    return list(SIGNAL_DESCRIPTOR_NAMES)


def combined_feature_names(
    lpc_settings: LpcSettings | None = None,
    matrix_statistics: Sequence[str] = MATRIX_STATISTICS,
) -> list[str]:
    """Return the compact 128-D combined feature schema."""

    resolved_lpc = lpc_settings or LpcSettings()
    names = signal_descriptor_names()
    names.extend(
        matrix_statistic_names(lpc_feature_names(resolved_lpc), matrix_statistics)
    )
    return names


def combined_feature_manifest(
    lpc_settings: LpcSettings | None = None,
    matrix_statistics: Sequence[str] = MATRIX_STATISTICS,
) -> dict[str, object]:
    """Return a serializable manifest for the combined feature schema."""

    names = combined_feature_names(lpc_settings, matrix_statistics)
    return {
        "schema": "combined_lpc_stats_v1",
        "feature_dim": len(names),
        "signal_descriptors": signal_descriptor_names(),
        "lpc_matrix_statistics": list(matrix_statistics),
        "feature_names": names,
    }


def extract_combined_features(
    samples: object,
    sample_rate_hz: int,
    lpc_matrix: object | None = None,
    audio_settings: AudioSettings | None = None,
    lpc_settings: LpcSettings | None = None,
    matrix_statistics: Sequence[str] = MATRIX_STATISTICS,
) -> np.ndarray:
    """Extract one fixed-length combined feature vector for an utterance."""

    resolved_lpc = lpc_settings or LpcSettings()
    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("extract_combined_features expects a mono 1-D signal")

    matrix = (
        extract_lpc_frames(
            signal,
            sample_rate_hz,
            lpc_settings=resolved_lpc,
            audio_settings=audio_settings,
        )
        if lpc_matrix is None
        else np.asarray(lpc_matrix, dtype=np.float32)
    )
    if matrix.ndim != 2:
        raise ValueError("LPC matrix must be 2-D")
    if matrix.shape[1] != resolved_lpc.frame_feature_count:
        raise ValueError(
            "LPC matrix width does not match configured feature count: "
            f"{matrix.shape[1]} != {resolved_lpc.frame_feature_count}"
        )

    descriptors = signal_descriptors(signal, sample_rate_hz)
    matrix_summary = summarize_feature_matrix(matrix, matrix_statistics)
    combined = np.concatenate((descriptors, matrix_summary)).astype(np.float32)
    expected_length = len(combined_feature_names(resolved_lpc, matrix_statistics))
    if combined.shape[0] != expected_length:
        raise ValueError("Combined feature vector has an unexpected length")
    if not np.all(np.isfinite(combined)):
        raise ValueError("Combined feature vector contains non-finite values")
    return combined


def signal_descriptors(samples: object, sample_rate_hz: int) -> np.ndarray:
    """Return 8 fixed signal-level descriptors for one mono waveform."""

    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")

    signal = np.asarray(samples, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal_descriptors expects a mono 1-D signal")

    duration_seconds = signal.size / float(sample_rate_hz)
    if signal.size == 0:
        return np.asarray([0.0] * len(SIGNAL_DESCRIPTOR_NAMES), dtype=np.float32)

    rms = float(np.sqrt(np.mean(np.square(signal))))
    zero_crossing_rate = _zero_crossing_rate(signal)
    peak = float(np.max(np.abs(signal)))
    centroid, bandwidth, rolloff, flatness = _spectral_descriptors(
        signal,
        sample_rate_hz,
    )
    return np.asarray(
        [
            duration_seconds,
            rms,
            zero_crossing_rate,
            peak,
            centroid,
            bandwidth,
            rolloff,
            flatness,
        ],
        dtype=np.float32,
    )


def _zero_crossing_rate(signal: np.ndarray) -> float:
    if signal.size < 2:
        return 0.0
    signs = np.signbit(signal)
    return float(np.mean(signs[1:] != signs[:-1]))


def _spectral_descriptors(
    signal: np.ndarray,
    sample_rate_hz: int,
    rolloff_fraction: float = 0.85,
) -> tuple[float, float, float, float]:
    if signal.size < 2:
        return 0.0, 0.0, 0.0, 0.0

    windowed = signal * np.hanning(signal.size)
    magnitudes = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(signal.size, d=1.0 / sample_rate_hz)
    total = float(np.sum(magnitudes))
    if total <= np.finfo(np.float64).eps:
        return 0.0, 0.0, 0.0, 0.0

    centroid = float(np.sum(frequencies * magnitudes) / total)
    bandwidth = float(
        np.sqrt(np.sum(((frequencies - centroid) ** 2) * magnitudes) / total)
    )
    cumulative = np.cumsum(magnitudes)
    rolloff_index = int(np.searchsorted(cumulative, rolloff_fraction * total))
    rolloff_index = min(rolloff_index, frequencies.size - 1)
    rolloff = float(frequencies[rolloff_index])

    epsilon = np.finfo(np.float64).eps
    adjusted = magnitudes + epsilon
    flatness = float(np.exp(np.mean(np.log(adjusted))) / np.mean(adjusted))
    return centroid, bandwidth, rolloff, flatness
