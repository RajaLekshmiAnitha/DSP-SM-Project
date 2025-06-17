"""Audit the downloaded raw Figshare dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from dsp_sm.audio.io import audit_audio_files
from dsp_sm.config import EXPECTED_SAMPLE_RATE_HZ
from dsp_sm.data.metadata import audit_metadata, load_metadata


def iter_wavs(dataset_root: Path) -> list[Path]:
    return sorted((dataset_root / "HC_AH").glob("*.wav")) + sorted(
        (dataset_root / "PD_AH").glob("*.wav")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/PD_DATASET"),
        help="Directory containing Demographics_age_sex.xlsx, HC_AH, and PD_AH.",
    )
    args = parser.parse_args()

    metadata = load_metadata(args.dataset_root / "Demographics_age_sex.xlsx")
    metadata_audit = audit_metadata(metadata, args.dataset_root)
    audio_audit = audit_audio_files(
        iter_wavs(args.dataset_root),
        EXPECTED_SAMPLE_RATE_HZ,
    )

    print(f"metadata_rows={metadata_audit.total_rows}")
    print(f"unique_sample_ids={metadata_audit.unique_sample_ids}")
    print(f"label_counts={metadata_audit.label_counts}")
    print(f"missing_audio={len(metadata_audit.missing_audio)}")
    print(f"audio_files={audio_audit.total_files}")
    print(f"sample_rate_counts={audio_audit.sample_rate_counts}")
    print(f"channel_counts={audio_audit.channel_counts}")
    print(f"duration_range_seconds=({audio_audit.min_duration_seconds:.3f}, "
          f"{audio_audit.max_duration_seconds:.3f})")

    if not metadata_audit.is_valid or not audio_audit.is_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
