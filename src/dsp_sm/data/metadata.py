"""Metadata loading and validation for the Figshare voice dataset."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from dsp_sm.config import LABEL_HEALTHY, LABEL_PARKINSON

REQUIRED_COLUMNS = ("Sample ID", "Label", "Age", "Sex")
LABEL_TO_FOLDER = {
    "HC": "HC_AH",
    "PwPD": "PD_AH",
}
LABEL_TO_INT = {
    "HC": LABEL_HEALTHY,
    "PwPD": LABEL_PARKINSON,
}


@dataclass(frozen=True)
class DatasetRecord:
    """One metadata row mapped to the expected local audio path."""

    sample_id: str
    label: str
    label_id: int
    age: float | None
    sex: str
    wav_path: Path | None = None


@dataclass(frozen=True)
class MetadataAudit:
    """Summary of dataset metadata consistency checks."""

    total_rows: int
    unique_sample_ids: int
    label_counts: dict[str, int]
    missing_columns: tuple[str, ...]
    duplicate_sample_ids: tuple[str, ...]
    unexpected_labels: tuple[str, ...]
    missing_audio: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not (
            self.missing_columns
            or self.duplicate_sample_ids
            or self.unexpected_labels
            or self.missing_audio
            or self.total_rows != self.unique_sample_ids
        )


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("pandas is required to load metadata workbooks") from exc
    return pd


def load_metadata(path: Path | str) -> Any:
    """Load the dataset metadata workbook into a pandas DataFrame."""

    pd = _require_pandas()
    return pd.read_excel(Path(path))


def _string_values(values: Iterable[Any]) -> list[str]:
    return [str(value).strip() for value in values]


def _missing_columns(columns: Iterable[str]) -> tuple[str, ...]:
    present = set(columns)
    return tuple(column for column in REQUIRED_COLUMNS if column not in present)


def expected_wav_path(dataset_root: Path, sample_id: str, label: str) -> Path | None:
    """Return the expected WAV path for a metadata row."""

    folder = LABEL_TO_FOLDER.get(label)
    if folder is None:
        return None
    return dataset_root / folder / f"{sample_id}.wav"


def records_from_dataframe(dataframe: Any, dataset_root: Path | None = None) -> list[DatasetRecord]:
    """Convert metadata rows to typed records."""

    missing = _missing_columns(dataframe.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {', '.join(missing)}")

    records: list[DatasetRecord] = []
    for row in dataframe.to_dict(orient="records"):
        sample_id = str(row["Sample ID"]).strip()
        label = str(row["Label"]).strip()
        wav_path = (
            expected_wav_path(dataset_root, sample_id, label)
            if dataset_root is not None
            else None
        )
        records.append(
            DatasetRecord(
                sample_id=sample_id,
                label=label,
                label_id=LABEL_TO_INT[label],
                age=None if row["Age"] != row["Age"] else float(row["Age"]),
                sex=str(row["Sex"]).strip(),
                wav_path=wav_path,
            )
        )
    return records


def audit_metadata(dataframe: Any, dataset_root: Path | None = None) -> MetadataAudit:
    """Audit labels, duplicate sample IDs, and expected audio-file presence."""

    missing_columns = _missing_columns(dataframe.columns)
    if missing_columns:
        return MetadataAudit(
            total_rows=len(dataframe),
            unique_sample_ids=0,
            label_counts={},
            missing_columns=missing_columns,
            duplicate_sample_ids=(),
            unexpected_labels=(),
            missing_audio=(),
        )

    sample_ids = _string_values(dataframe["Sample ID"])
    labels = _string_values(dataframe["Label"])
    label_counts = dict(Counter(labels))
    id_counts = Counter(sample_ids)
    duplicate_ids = tuple(sorted(sample_id for sample_id, count in id_counts.items() if count > 1))
    unexpected_labels = tuple(sorted(set(labels) - set(LABEL_TO_FOLDER)))

    missing_audio: list[str] = []
    if dataset_root is not None:
        root = Path(dataset_root)
        for sample_id, label in zip(sample_ids, labels, strict=True):
            wav_path = expected_wav_path(root, sample_id, label)
            if wav_path is None or not wav_path.exists():
                missing_audio.append(sample_id)

    return MetadataAudit(
        total_rows=len(sample_ids),
        unique_sample_ids=len(set(sample_ids)),
        label_counts=label_counts,
        missing_columns=(),
        duplicate_sample_ids=duplicate_ids,
        unexpected_labels=unexpected_labels,
        missing_audio=tuple(missing_audio),
    )

