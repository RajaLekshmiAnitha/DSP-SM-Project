"""LPC-family feature extraction for sustained-vowel audio."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, solve_toeplitz

from dsp_sm.config import AudioSettings, LpcSettings


@dataclass(frozen=True)
class FrameSpec:
    """Frame geometry derived from an audio sample rate."""

    sample_rate_hz: int
    frame_length: int
    frame_shift: int


def frame_spec(sample_rate_hz: int, settings: AudioSettings | None = None) -> FrameSpec:
    """Return frame length and shift in samples."""

    resolved_settings = settings or AudioSettings()
    frame_length = int(round(sample_rate_hz * resolved_settings.frame_length_ms / 1000))
    frame_shift = int(round(sample_rate_hz * resolved_settings.frame_shift_ms / 1000))
    if frame_length <= 0 or frame_shift <= 0:
        raise ValueError("Frame length and shift must be positive")
    return FrameSpec(
        sample_rate_hz=sample_rate_hz,
        frame_length=frame_length,
        frame_shift=frame_shift,
    )


def lpc_feature_names(settings: LpcSettings | None = None) -> list[str]:
    """Return feature names in notebook export order."""

    resolved_settings = settings or LpcSettings()
    return (
        [f"a{i}" for i in range(1, resolved_settings.order + 1)]
        + [f"c{i}" for i in range(1, resolved_settings.lpcc_count)]
        + [f"F{i}" for i in range(1, resolved_settings.formant_count + 1)]
        + [f"B{i}" for i in range(1, resolved_settings.formant_count + 1)]
    )


def lpc_coefficients(samples: object, order: int = 12) -> np.ndarray:
    """Compute LPC polynomial coefficients `a0..ap` with `a0 == 1`."""

    signal = np.asarray(samples, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("lpc_coefficients expects a mono 1-D signal")
    if order <= 0:
        raise ValueError("LPC order must be positive")
    if signal.size <= order:
        raise ValueError("Signal is too short for the requested LPC order")

    signal = signal - np.mean(signal)
    energy = float(np.dot(signal, signal))
    if energy <= np.finfo(np.float64).eps:
        raise ValueError("Cannot compute LPC for silent signal")

    autocorr = np.correlate(signal, signal, mode="full")[signal.size - 1 :]
    autocorr = autocorr[: order + 1]
    autocorr[0] += np.finfo(np.float64).eps * max(1.0, autocorr[0])

    try:
        coeffs = solve_toeplitz(
            (autocorr[:-1], autocorr[:-1]),
            -autocorr[1:],
        )
    except (LinAlgError, ValueError) as exc:
        raise ValueError("LPC solve failed for ill-conditioned frame") from exc

    return np.concatenate(([1.0], coeffs)).astype(np.float64)


def lpc_to_lpcc(lpc: object, num_ceps: int = 13) -> np.ndarray:
    """Convert LPC polynomial coefficients to LPCCs, dropping `c0`."""

    coeffs = np.asarray(lpc, dtype=np.float64)
    if coeffs.ndim != 1 or coeffs.size < 2:
        raise ValueError("lpc_to_lpcc expects LPC coefficients a0..ap")
    if num_ceps < 2:
        raise ValueError("num_ceps must include c0 and at least one cepstral value")

    order = coeffs.size - 1
    cepstra = np.zeros(num_ceps, dtype=np.float64)
    cepstra[0] = -np.log(coeffs[0]) if coeffs[0] > 0 else 0.0

    for n in range(1, num_ceps):
        acc = 0.0
        for k in range(1, n):
            coeff_index = n - k
            if coeff_index <= order:
                acc += (k / n) * cepstra[k] * coeffs[coeff_index]
        cepstra[n] = -coeffs[n] - acc if n <= order else -acc

    return cepstra[1:]


def formants_and_bandwidths(
    lpc: object,
    sample_rate_hz: int,
    n_formants: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate formants and bandwidths from LPC roots."""

    coeffs = np.asarray(lpc, dtype=np.float64)
    if coeffs.ndim != 1 or coeffs.size < 2:
        raise ValueError("formants_and_bandwidths expects LPC coefficients")

    roots = np.roots(coeffs)
    roots = roots[np.isfinite(roots)]
    roots = roots[np.imag(roots) > 0]
    if roots.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    angles = np.angle(roots)
    freqs = angles * (sample_rate_hz / (2.0 * np.pi))
    valid = (freqs > 0.0) & (freqs < sample_rate_hz / 2.0)
    roots = roots[valid]
    freqs = freqs[valid]
    if roots.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    order = np.argsort(freqs)[:n_formants]
    selected_roots = roots[order]
    selected_freqs = freqs[order]
    radii = np.clip(np.abs(selected_roots), np.finfo(np.float64).eps, 0.999999)
    bandwidths = -0.5 * (sample_rate_hz / np.pi) * np.log(radii)
    return selected_freqs.astype(np.float64), bandwidths.astype(np.float64)


def extract_frame_features(
    frame: object,
    sample_rate_hz: int,
    settings: LpcSettings | None = None,
) -> np.ndarray:
    """Extract the 30-D LPC-family feature vector for one frame."""

    resolved_settings = settings or LpcSettings()
    lpc = lpc_coefficients(frame, order=resolved_settings.order)
    lpcc = lpc_to_lpcc(lpc, num_ceps=resolved_settings.lpcc_count)
    formants, bandwidths = formants_and_bandwidths(
        lpc,
        sample_rate_hz,
        n_formants=resolved_settings.formant_count,
    )
    formants = _pad_feature(formants, resolved_settings.formant_count)
    bandwidths = _pad_feature(bandwidths, resolved_settings.formant_count)
    features = np.concatenate((lpc[1:], lpcc, formants, bandwidths))
    return features.astype(np.float32)


def extract_lpc_frames(
    samples: object,
    sample_rate_hz: int,
    lpc_settings: LpcSettings | None = None,
    audio_settings: AudioSettings | None = None,
    energy_threshold: float = 1e-4,
) -> np.ndarray:
    """Extract LPC-family features for overlapping non-silent frames."""

    resolved_lpc = lpc_settings or LpcSettings()
    spec = frame_spec(sample_rate_hz, audio_settings)
    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("extract_lpc_frames expects a mono 1-D signal")
    if signal.size < spec.frame_length:
        return np.empty((0, resolved_lpc.frame_feature_count), dtype=np.float32)

    window = np.hamming(spec.frame_length).astype(np.float32)
    features: list[np.ndarray] = []
    for start in range(0, signal.size - spec.frame_length + 1, spec.frame_shift):
        frame = signal[start : start + spec.frame_length] * window
        if float(np.sum(np.abs(frame))) < energy_threshold:
            continue
        try:
            features.append(extract_frame_features(frame, sample_rate_hz, resolved_lpc))
        except ValueError:
            continue

    if not features:
        return np.empty((0, resolved_lpc.frame_feature_count), dtype=np.float32)
    return np.vstack(features).astype(np.float32)


def _pad_feature(values: np.ndarray, target_length: int) -> np.ndarray:
    if values.size >= target_length:
        return values[:target_length]
    return np.pad(values, (0, target_length - values.size), constant_values=0.0)

