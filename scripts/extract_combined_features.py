"""Export compact combined acoustic features for each utterance."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from dsp_sm.audio.io import load_waveform
from dsp_sm.config import LABEL_NAMES
from dsp_sm.features.combined import (
    combined_feature_manifest,
    combined_feature_names,
    extract_combined_features,
)
from dsp_sm.training.sequences import FOLDER_LABELS, load_feature_matrix


def extract_combined_dataset(
    input_root: Path,
    lpc_root: Path,
    output_csv: Path,
    manifest_json: Path,
) -> dict[str, object]:
    """Write one compact combined feature row per generated LPC matrix."""

    feature_names = combined_feature_names()
    counts = {
        "records_written": 0,
        "feature_dim": len(feature_names),
        "class_counts": {name: 0 for name in LABEL_NAMES.values()},
    }

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "folder", "label", *feature_names])
        for folder, label, lpc_path in iter_lpc_paths(lpc_root):
            wav_path = input_root / folder / f"{lpc_path.stem}.wav"
            if not wav_path.exists():
                raise FileNotFoundError(f"Missing paired WAV file: {wav_path}")

            samples, sample_rate_hz = load_waveform(wav_path)
            lpc_matrix = load_feature_matrix(lpc_path)
            vector = extract_combined_features(
                samples,
                sample_rate_hz,
                lpc_matrix=lpc_matrix,
            )
            writer.writerow(
                [
                    lpc_path.stem,
                    folder,
                    label,
                    *[f"{float(value):.8g}" for value in vector],
                ]
            )
            counts["records_written"] += 1
            counts["class_counts"][LABEL_NAMES[label]] += 1

    manifest = combined_feature_manifest()
    manifest.update(
        {
            "input_root": str(input_root),
            "lpc_root": str(lpc_root),
            "output_csv": str(output_csv),
            "records_written": counts["records_written"],
            "class_counts": counts["class_counts"],
        }
    )
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return counts


def iter_lpc_paths(lpc_root: Path) -> list[tuple[str, int, Path]]:
    """Return generated LPC CSV files with folder-derived labels."""

    paths: list[tuple[str, int, Path]] = []
    for folder, label in FOLDER_LABELS.items():
        paths.extend(
            (folder, label, path)
            for path in sorted((lpc_root / folder).glob("*.csv"))
        )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/processed/preprocessed"),
        help="Directory containing preprocessed HC_AH and PD_AH WAV folders.",
    )
    parser.add_argument(
        "--lpc-root",
        type=Path,
        default=Path("data/processed/lpc_features"),
        help="Directory containing generated LPC CSV folders.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/processed/combined_features.csv"),
        help="Path for the combined wide feature table.",
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=Path("data/processed/combined_feature_manifest.json"),
        help="Path for the combined feature schema manifest.",
    )
    args = parser.parse_args()

    counts = extract_combined_dataset(
        input_root=args.input_root,
        lpc_root=args.lpc_root,
        output_csv=args.output_csv,
        manifest_json=args.manifest_json,
    )
    for key, value in counts.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
