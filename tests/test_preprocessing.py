import numpy as np

from dsp_sm.audio.preprocessing import pre_emphasize, preprocess_signal, trim_silence
from dsp_sm.config import AudioSettings


def test_pre_emphasize_keeps_first_sample_and_filters_rest() -> None:
    samples = np.asarray([1.0, 0.5, 0.25], dtype=np.float32)

    emphasized = pre_emphasize(samples, coefficient=0.5)

    np.testing.assert_allclose(emphasized, [1.0, 0.0, 0.0])


def test_trim_silence_keeps_active_span() -> None:
    samples = np.asarray([0.0, 0.001, 0.1, 0.2, 0.001, 0.0], dtype=np.float32)

    trimmed = trim_silence(samples, top_db=20)

    np.testing.assert_allclose(trimmed, [0.1, 0.2])


def test_preprocess_signal_reports_empty_silent_audio() -> None:
    samples = np.zeros(8, dtype=np.float32)

    processed, summary = preprocess_signal(samples, 8000, settings=AudioSettings())

    assert processed.size == 0
    assert summary.was_trimmed_to_empty
    assert summary.original_samples == 8

