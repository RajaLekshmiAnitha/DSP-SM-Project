from pathlib import Path

import pytest

from dsp_sm.data.metadata import audit_metadata, expected_wav_path, records_from_dataframe


def test_metadata_audit_accepts_expected_columns_with_balanced_labels() -> None:
    pandas = pytest.importorskip("pandas")
    dataframe = pandas.DataFrame(
        {
            "Sample ID": ["AH_001", "AH_002"],
            "Label": ["HC", "PwPD"],
            "Age": [45, 67],
            "Sex": ["F", "M"],
        }
    )

    audit = audit_metadata(dataframe)

    assert audit.is_valid
    assert audit.total_rows == 2
    assert audit.unique_sample_ids == 2
    assert audit.label_counts == {"HC": 1, "PwPD": 1}


def test_metadata_audit_reports_duplicates_and_unexpected_labels() -> None:
    pandas = pytest.importorskip("pandas")
    dataframe = pandas.DataFrame(
        {
            "Sample ID": ["AH_001", "AH_001"],
            "Label": ["HC", "Other"],
            "Age": [45, 67],
            "Sex": ["F", "M"],
        }
    )

    audit = audit_metadata(dataframe)

    assert not audit.is_valid
    assert audit.duplicate_sample_ids == ("AH_001",)
    assert audit.unexpected_labels == ("Other",)


def test_expected_wav_path_maps_labels_to_source_folders() -> None:
    root = Path("data/raw/PD_DATASET")

    assert expected_wav_path(root, "AH_001", "HC") == root / "HC_AH" / "AH_001.wav"
    assert expected_wav_path(root, "AH_002", "PwPD") == root / "PD_AH" / "AH_002.wav"


def test_records_convert_source_labels_to_numeric_ids() -> None:
    pandas = pytest.importorskip("pandas")
    dataframe = pandas.DataFrame(
        {
            "Sample ID": ["AH_001", "AH_002"],
            "Label": ["HC", "PwPD"],
            "Age": [45, 67],
            "Sex": ["F", "M"],
        }
    )

    records = records_from_dataframe(dataframe)

    assert [record.label_id for record in records] == [0, 1]

