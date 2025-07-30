import numpy as np

from dsp_sm.features.statistics import (
    MATRIX_STATISTICS,
    matrix_statistic_names,
    rank_feature_separation,
    summarize_feature_matrix,
)


def test_matrix_statistic_names_expand_each_feature() -> None:
    names = matrix_statistic_names(["a1", "a2"])

    assert names == [
        "a1_mean",
        "a1_std",
        "a1_min",
        "a1_max",
        "a2_mean",
        "a2_std",
        "a2_min",
        "a2_max",
    ]


def test_summarize_feature_matrix_flattens_column_statistics() -> None:
    matrix = np.asarray([[1.0, 10.0], [3.0, 14.0]], dtype=np.float32)

    summary = summarize_feature_matrix(matrix)

    assert summary.shape == (2 * len(MATRIX_STATISTICS),)
    np.testing.assert_allclose(summary, [2.0, 1.0, 1.0, 3.0, 12.0, 2.0, 10.0, 14.0])


def test_summarize_feature_matrix_handles_empty_input() -> None:
    summary = summarize_feature_matrix(np.empty((0, 2), dtype=np.float32))

    np.testing.assert_allclose(summary, [0.0] * 8)


def test_rank_feature_separation_orders_by_effect_size() -> None:
    features = np.asarray(
        [
            [1.0, 1.0],
            [1.1, 1.2],
            [4.0, 1.3],
            [4.1, 1.4],
        ]
    )
    labels = np.asarray([0, 0, 1, 1])

    rankings = rank_feature_separation(features, labels, ["wide_gap", "small_gap"])

    assert rankings[0]["feature"] == "wide_gap"
    assert rankings[0]["standardized_mean_difference"] > 0
