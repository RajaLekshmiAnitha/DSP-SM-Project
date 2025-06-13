"""Audio file inspection helpers."""

from __future__ import annotations

import json
import subprocess
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class AudioInfo:
    """Header-level information for an audio file."""

    path: Path
    sample_rate_hz: int
    channels: int
    duration_seconds: float
    codec: str


@dataclass(frozen=True)
class AudioAudit:
    """Summary of audio-file consistency checks."""

    total_files: int
    sample_rate_counts: dict[int, int]
    channel_counts: dict[int, int]
    mismatched_sample_rates: tuple[Path, ...]
    unreadable_files: tuple[Path, ...]
    min_duration_seconds: float | None
    max_duration_seconds: float | None

    @property
    def is_valid(self) -> bool:
        return not self.mismatched_sample_rates and not self.unreadable_files


def probe_audio(path: Path | str) -> AudioInfo:
    """Read audio metadata without loading the full waveform."""

    audio_path = Path(path)
    return (
        _probe_with_soundfile(audio_path)
        or _probe_with_wave(audio_path)
        or _probe_with_ffprobe(audio_path)
    )


def audit_audio_files(
    paths: Iterable[Path | str],
    expected_sample_rate_hz: int,
) -> AudioAudit:
    """Audit sample rates, channels, durations, and unreadable files."""

    infos: list[AudioInfo] = []
    unreadable: list[Path] = []
    mismatched: list[Path] = []

    for raw_path in paths:
        path = Path(raw_path)
        try:
            info = probe_audio(path)
        except RuntimeError:
            unreadable.append(path)
            continue

        infos.append(info)
        if info.sample_rate_hz != expected_sample_rate_hz:
            mismatched.append(path)

    durations = [info.duration_seconds for info in infos]
    return AudioAudit(
        total_files=len(infos) + len(unreadable),
        sample_rate_counts=dict(Counter(info.sample_rate_hz for info in infos)),
        channel_counts=dict(Counter(info.channels for info in infos)),
        mismatched_sample_rates=tuple(mismatched),
        unreadable_files=tuple(unreadable),
        min_duration_seconds=min(durations) if durations else None,
        max_duration_seconds=max(durations) if durations else None,
    )


def _probe_with_soundfile(path: Path) -> AudioInfo | None:
    try:
        import soundfile as sf
    except ImportError:
        return None

    info = sf.info(path)
    return AudioInfo(
        path=path,
        sample_rate_hz=int(info.samplerate),
        channels=int(info.channels),
        duration_seconds=float(info.frames) / float(info.samplerate),
        codec=str(info.subtype or info.format),
    )


def _probe_with_wave(path: Path) -> AudioInfo | None:
    try:
        with wave.open(str(path), "rb") as wav:
            sample_rate_hz = wav.getframerate()
            frames = wav.getnframes()
            channels = wav.getnchannels()
    except (wave.Error, EOFError):
        return None

    return AudioInfo(
        path=path,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        duration_seconds=frames / sample_rate_hz,
        codec="wav",
    )


def _probe_with_ffprobe(path: Path) -> AudioInfo:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=sample_rate,duration,channels,codec_name",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Unable to probe audio file: {path}") from exc

    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio stream found in file: {path}")

    stream = streams[0]
    return AudioInfo(
        path=path,
        sample_rate_hz=int(stream["sample_rate"]),
        channels=int(stream["channels"]),
        duration_seconds=float(stream.get("duration") or 0.0),
        codec=str(stream.get("codec_name") or "unknown"),
    )
