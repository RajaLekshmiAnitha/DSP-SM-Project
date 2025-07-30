import numpy as np

from dsp_sm.training.tabular import (
    apply_split_assignments,
    load_decision_feature_table,
    load_split_assignments,
    load_wide_feature_table,
    merge_datasets_on_sample_id,
    split_tabular_dataset,
)


def test_load_wide_feature_table_reads_numeric_columns(tmp_path) -> None:
    path = tmp_path / "combined.csv"
    path.write_text(
        "sample_id,folder,label,f1,f2\n"
        "a,HC_AH,0,1.0,2.0\n"
        "b,PD_AH,1,3.0,4.0\n",
        encoding="utf-8",
    )

    dataset = load_wide_feature_table(path)

    assert dataset.sample_ids == ("a", "b")
    assert dataset.feature_names == ("f1", "f2")
    np.testing.assert_allclose(dataset.features, [[1.0, 2.0], [3.0, 4.0]])


def test_split_tabular_dataset_uses_existing_split_column(tmp_path) -> None:
    path = tmp_path / "decisions.csv"
    path.write_text(
        "split,sample_id,score,label\n"
        "train,a,1.0,0\n"
        "test,b,2.0,1\n"
        "train,c,3.0,0\n",
        encoding="utf-8",
    )

    dataset = load_decision_feature_table(path)
    split = split_tabular_dataset(dataset)

    assert split.train_ids == ("a", "c")
    assert split.test_ids == ("b",)


def test_apply_split_assignments_attaches_external_split(tmp_path) -> None:
    wide_path = tmp_path / "wide.csv"
    split_path = tmp_path / "splits.csv"
    wide_path.write_text(
        "sample_id,folder,label,f1\n"
        "a,HC_AH,0,1.0\n"
        "b,PD_AH,1,2.0\n",
        encoding="utf-8",
    )
    split_path.write_text(
        "split,sample_id,score,label\n"
        "train,a,1.0,0\n"
        "test,b,2.0,1\n",
        encoding="utf-8",
    )

    dataset = load_wide_feature_table(wide_path)
    assignments = load_split_assignments(split_path)
    split_dataset = apply_split_assignments(dataset, assignments)

    assert split_dataset.splits == ("train", "test")


def test_merge_datasets_on_sample_id_concatenates_features(tmp_path) -> None:
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"
    first_path.write_text(
        "split,sample_id,hmm_score,label\n"
        "train,a,1.0,0\n"
        "test,b,2.0,1\n",
        encoding="utf-8",
    )
    second_path.write_text(
        "split,sample_id,gmm_score,label\n"
        "train,a,3.0,0\n"
        "test,b,4.0,1\n",
        encoding="utf-8",
    )

    merged = merge_datasets_on_sample_id(
        [
            load_decision_feature_table(first_path),
            load_decision_feature_table(second_path),
        ]
    )

    assert merged.feature_names == ("hmm_score", "gmm_score")
    assert merged.splits == ("train", "test")
    np.testing.assert_allclose(merged.features, [[1.0, 3.0], [2.0, 4.0]])
