"""Signal-level preprocessing recovered from the source notebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsp_sm.config import AudioSettings


@dataclass(frozen=True)
class PreprocessingSummary:
    """Length and sample-rate metadata for one preprocessed signal."""

    original_samples: int
    processed_samples: int
    sample_rate_hz: int

    @property
    def was_trimmed_to_empty(self) -> bool:
        return self.original_samples > 0 and self.processed_samples == 0


def pre_emphasize(samples: object, coefficient: float = 0.97) -> np.ndarray:
    """Apply first-order pre-emphasis to a 1-D waveform."""

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("pre_emphasize expects a mono 1-D signal")
    if signal.size == 0:
        return signal.copy()
    if signal.size == 1:
        return signal.copy()

    emphasized = np.empty_like(signal, dtype=np.float32)
    emphasized[0] = signal[0]
    emphasized[1:] = signal[1:] - coefficient * signal[:-1]
    return emphasized


def trim_silence(samples: object, top_db: float = 20.0) -> np.ndarray:
    """Trim leading and trailing low-amplitude samples.

    This is a lightweight amplitude-threshold equivalent of the notebook's
    `librosa.effects.trim(..., top_db=20)` step. It keeps the contiguous span
    whose absolute amplitude is within `top_db` of the signal peak.
    """

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("trim_silence expects a mono 1-D signal")
    if signal.size == 0:
        return signal.copy()

    peak = float(np.max(np.abs(signal)))
    if peak <= np.finfo(np.float32).eps:
        return signal[:0].copy()

    threshold = peak * float(10 ** (-top_db / 20.0))
    active = np.flatnonzero(np.abs(signal) >= threshold)
    if active.size == 0:
        return signal[:0].copy()
    return signal[active[0] : active[-1] + 1].copy()


def preprocess_signal(
    samples: object,
    sample_rate_hz: int,
    settings: AudioSettings | None = None,
) -> tuple[np.ndarray, PreprocessingSummary]:
    """Apply pre-emphasis and silence trimming to a waveform."""

    resolved_settings = settings or AudioSettings()
    signal = np.asarray(samples, dtype=np.float32)
    emphasized = pre_emphasize(signal, coefficient=resolved_settings.pre_emphasis)
    trimmed = trim_silence(emphasized, top_db=resolved_settings.trim_top_db)
    return trimmed, PreprocessingSummary(
        original_samples=int(signal.size),
        processed_samples=int(trimmed.size),
        sample_rate_hz=int(sample_rate_hz),
    )

