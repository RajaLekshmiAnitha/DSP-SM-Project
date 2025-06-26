"""Extract 30-D LPC-family frame features from preprocessed WAV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dsp_sm.audio.io import load_waveform
from dsp_sm.features.lpc import extract_lpc_frames, lpc_feature_names


def iter_source_wavs(input_root: Path) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    for folder in ("HC_AH", "PD_AH"):
        folder_paths = sorted((input_root / folder).glob("*.wav"))
        pairs.extend((folder, path) for path in folder_paths)
    return pairs


def save_feature_matrix(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, matrix, delimiter=",", fmt="%.8g")


def extract_lpc_dataset(
    input_root: Path,
    output_root: Path,
    skip_empty: bool = True,
) -> dict[str, int]:
    counts = {
        "files_seen": 0,
        "files_written": 0,
        "empty_matrices": 0,
        "feature_dim": len(lpc_feature_names()),
    }

    for folder, wav_path in iter_source_wavs(input_root):
        counts["files_seen"] += 1
        samples, sample_rate_hz = load_waveform(wav_path)
        matrix = extract_lpc_frames(samples, sample_rate_hz)
        if matrix.size == 0:
            counts["empty_matrices"] += 1
            if skip_empty:
                continue

        output_path = output_root / folder / f"{wav_path.stem}.csv"
        save_feature_matrix(output_path, matrix)
        counts["files_written"] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/processed/preprocessed"),
        help="Directory containing preprocessed HC_AH and PD_AH folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/lpc_features"),
        help="Directory where per-file LPC CSV matrices should be written.",
    )
    parser.add_argument(
        "--write-empty",
        action="store_true",
        help="Write empty matrices instead of skipping files with no valid frames.",
    )
    args = parser.parse_args()

    counts = extract_lpc_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        skip_empty=not args.write_empty,
    )
    for key, value in counts.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()

