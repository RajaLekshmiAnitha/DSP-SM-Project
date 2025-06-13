import wave

from dsp_sm.audio.io import audit_audio_files, probe_audio


def test_probe_audio_reads_standard_pcm_wav(tmp_path) -> None:
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\0\0" * 800)

    info = probe_audio(wav_path)

    assert info.sample_rate_hz == 8000
    assert info.channels == 1
    assert info.duration_seconds == 0.1


def test_audit_audio_files_reports_sample_rate_mismatch(tmp_path) -> None:
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0\0" * 160)

    audit = audit_audio_files([wav_path], expected_sample_rate_hz=8000)

    assert not audit.is_valid
    assert audit.sample_rate_counts == {16000: 1}
    assert audit.mismatched_sample_rates == (wav_path,)

