import numpy as np

from dsp_sm.training.sequences import (
    fit_frame_scaler,
    load_lpc_sequence_records,
    stratified_split,
    transform_records,
    validate_consistent_feature_dim,
)


def write_matrix(path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.full((3, 2), value, dtype=np.float32)
    np.savetxt(path, matrix, delimiter=",")


def test_load_lpc_sequence_records_maps_folders_to_labels(tmp_path) -> None:
    write_matrix(tmp_path / "HC_AH" / "hc_001.csv", 1.0)
    write_matrix(tmp_path / "PD_AH" / "pd_001.csv", 2.0)

    records = load_lpc_sequence_records(tmp_path)

    assert len(records) == 2
    assert [record.label for record in records] == [0, 1]
    assert [record.n_features for record in records] == [2, 2]


def test_split_and_scaler_fit_only_on_train_records(tmp_path) -> None:
    for index in range(4):
        write_matrix(tmp_path / "HC_AH" / f"hc_{index}.csv", float(index))
        write_matrix(tmp_path / "PD_AH" / f"pd_{index}.csv", float(index + 10))

    records = load_lpc_sequence_records(tmp_path)
    split = stratified_split(records, test_size=0.25, random_state=42)
    scaler = fit_frame_scaler(split.train)
    transformed_train = transform_records(split.train, scaler)
    transformed_test = transform_records(split.test, scaler)

    assert len(split.train) == 6
    assert len(split.test) == 2
    assert validate_consistent_feature_dim(transformed_train) == 2
    assert validate_consistent_feature_dim(transformed_test) == 2
    np.testing.assert_allclose(
        np.vstack([record.frames for record in transformed_train]).mean(axis=0),
        [0.0, 0.0],
        atol=1e-6,
    )

