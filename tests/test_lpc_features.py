import numpy as np

from dsp_sm.config import LpcSettings
from dsp_sm.features.lpc import (
    extract_frame_features,
    extract_lpc_frames,
    formants_and_bandwidths,
    frame_spec,
    lpc_coefficients,
    lpc_feature_names,
    lpc_to_lpcc,
)


def sine_wave(sample_rate_hz: int = 8000, seconds: float = 0.08) -> np.ndarray:
    t = np.arange(int(sample_rate_hz * seconds), dtype=np.float32) / sample_rate_hz
    return np.sin(2 * np.pi * 220 * t).astype(np.float32)


def test_frame_spec_matches_notebook_defaults() -> None:
    spec = frame_spec(8000)

    assert spec.frame_length == 160
    assert spec.frame_shift == 80


def test_feature_names_match_30d_export_order() -> None:
    names = lpc_feature_names()

    assert len(names) == LpcSettings().frame_feature_count
    assert names[:3] == ["a1", "a2", "a3"]
    assert names[12:15] == ["c1", "c2", "c3"]
    assert names[-6:] == ["F1", "F2", "F3", "B1", "B2", "B3"]


def test_lpc_coefficients_include_a0() -> None:
    coeffs = lpc_coefficients(sine_wave(), order=12)

    assert coeffs.shape == (13,)
    assert coeffs[0] == 1.0
    assert np.all(np.isfinite(coeffs))


def test_lpcc_drops_c0_and_returns_12_values() -> None:
    lpcc = lpc_to_lpcc(lpc_coefficients(sine_wave(), order=12), num_ceps=13)

    assert lpcc.shape == (12,)
    assert np.all(np.isfinite(lpcc))


def test_formants_and_bandwidths_are_finite() -> None:
    formants, bandwidths = formants_and_bandwidths(
        lpc_coefficients(sine_wave(), order=12),
        sample_rate_hz=8000,
        n_formants=3,
    )

    assert formants.shape == bandwidths.shape
    assert formants.size <= 3
    assert np.all(np.isfinite(formants))
    assert np.all(np.isfinite(bandwidths))


def test_extract_frame_features_returns_30d_vector() -> None:
    features = extract_frame_features(sine_wave(seconds=0.02), sample_rate_hz=8000)

    assert features.shape == (30,)
    assert features.dtype == np.float32


def test_extract_lpc_frames_returns_30d_matrix() -> None:
    matrix = extract_lpc_frames(sine_wave(seconds=0.08), sample_rate_hz=8000)

    assert matrix.ndim == 2
    assert matrix.shape[1] == 30
    assert matrix.shape[0] > 0


def test_extract_lpc_frames_returns_empty_matrix_for_short_audio() -> None:
    matrix = extract_lpc_frames(np.zeros(8, dtype=np.float32), sample_rate_hz=8000)

    assert matrix.shape == (0, 30)

