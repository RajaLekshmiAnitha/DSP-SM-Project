"""Preprocess raw sustained-vowel WAV files into ignored processed audio."""

from __future__ import annotations

import argparse
from pathlib import Path

from dsp_sm.audio.io import load_waveform, write_waveform
from dsp_sm.audio.preprocessing import preprocess_signal
from dsp_sm.config import AudioSettings


def iter_source_wavs(dataset_root: Path) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    for folder in ("HC_AH", "PD_AH"):
        folder_paths = sorted((dataset_root / folder).glob("*.wav"))
        pairs.extend((folder, path) for path in folder_paths)
    return pairs


def preprocess_dataset(dataset_root: Path, output_root: Path) -> int:
    settings = AudioSettings()
    processed = 0
    for folder, wav_path in iter_source_wavs(dataset_root):
        samples, sample_rate_hz = load_waveform(wav_path)
        if sample_rate_hz != settings.expected_sample_rate_hz:
            msg = (
                f"Unexpected sample rate for {wav_path}: {sample_rate_hz} Hz "
                f"!= {settings.expected_sample_rate_hz} Hz"
            )
            raise ValueError(msg)

        cleaned, summary = preprocess_signal(samples, sample_rate_hz, settings=settings)
        if summary.was_trimmed_to_empty:
            continue

        write_waveform(output_root / folder / wav_path.name, cleaned, sample_rate_hz)
        processed += 1
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/PD_DATASET"),
        help="Directory containing raw HC_AH and PD_AH folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/preprocessed"),
        help="Directory where preprocessed WAV files should be written.",
    )
    args = parser.parse_args()

    count = preprocess_dataset(args.dataset_root, args.output_root)
    print(f"processed_audio_files={count}")


if __name__ == "__main__":
    main()
