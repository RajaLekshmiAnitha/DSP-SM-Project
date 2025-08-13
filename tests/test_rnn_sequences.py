import numpy as np

from dsp_sm.training.rnn_sequences import (
    pad_sequence_records,
    prepare_rnn_sequence_split,
    sequence_length_summary,
)
from dsp_sm.training.sequences import SequenceRecord


def make_record(sample_id: str, label: int, frames: np.ndarray) -> SequenceRecord:
    return SequenceRecord(
        sample_id=sample_id,
        label=label,
        folder="HC_AH" if label == 0 else "PD_AH",
        path=None,
        frames=frames.astype(np.float32),
    )


def test_pad_sequence_records_preserves_lengths_and_labels() -> None:
    records = (
        make_record("a", 0, np.ones((2, 3))),
        make_record("b", 1, np.full((4, 3), 2.0)),
    )

    batch = pad_sequence_records(records, max_frames=3)

    assert batch.values.shape == (2, 3, 3)
    assert batch.lengths.tolist() == [2, 3]
    assert batch.labels.tolist() == [0, 1]
    np.testing.assert_allclose(batch.values[0, 2], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(batch.values[1, -1], [2.0, 2.0, 2.0])


def test_sequence_length_summary_reports_frame_range() -> None:
    records = (
        make_record("a", 0, np.ones((2, 3))),
        make_record("b", 1, np.ones((5, 3))),
    )

    summary = sequence_length_summary(records)

    assert summary["records"] == 2
    assert summary["feature_dim"] == 3
    assert summary["min_frames"] == 2
    assert summary["max_frames"] == 5


def test_prepare_rnn_sequence_split_uses_training_max_frames(tmp_path) -> None:
    (tmp_path / "HC_AH").mkdir()
    (tmp_path / "PD_AH").mkdir()
    for index in range(4):
        np.savetxt(
            tmp_path / "HC_AH" / f"hc_{index}.csv",
            np.full((index + 2, 2), float(index)),
            delimiter=",",
        )
        np.savetxt(
            tmp_path / "PD_AH" / f"pd_{index}.csv",
            np.full((index + 3, 2), float(index + 10)),
            delimiter=",",
        )

    split = prepare_rnn_sequence_split(tmp_path, test_size=0.25, random_state=42)

    assert split.train.n_records == 6
    assert split.test.n_records == 2
    assert split.feature_dim == 2
    assert split.train.max_frames == split.max_frames
    assert split.test.max_frames == split.max_frames
