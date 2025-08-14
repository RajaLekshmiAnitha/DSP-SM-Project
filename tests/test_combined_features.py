import numpy as np

from dsp_sm.features.combined import (
    combined_feature_manifest,
    combined_feature_names,
    extract_combined_features,
    signal_descriptor_names,
    signal_descriptors,
)


def sine_wave(sample_rate_hz: int = 8000, seconds: float = 0.08) -> np.ndarray:
    t = np.arange(int(sample_rate_hz * seconds), dtype=np.float32) / sample_rate_hz
    return np.sin(2 * np.pi * 220 * t).astype(np.float32)


def test_combined_feature_names_are_128d() -> None:
    names = combined_feature_names()

    assert len(signal_descriptor_names()) == 8
    assert len(names) == 128
    assert names[:2] == ["duration_seconds", "rms_amplitude"]
    assert names[-1] == "B3_max"


def test_combined_feature_manifest_matches_names() -> None:
    manifest = combined_feature_manifest()

    assert manifest["schema"] == "combined_lpc_stats_v1"
    assert manifest["feature_dim"] == len(combined_feature_names())


def test_signal_descriptors_are_finite_for_sine_wave() -> None:
    descriptors = signal_descriptors(sine_wave(), sample_rate_hz=8000)

    assert descriptors.shape == (8,)
    assert np.all(np.isfinite(descriptors))
    assert descriptors[0] > 0


def test_extract_combined_features_uses_existing_lpc_matrix() -> None:
    signal = sine_wave()
    matrix = np.ones((4, 30), dtype=np.float32)

    features = extract_combined_features(signal, sample_rate_hz=8000, lpc_matrix=matrix)

    assert features.shape == (128,)
    assert np.all(np.isfinite(features))
