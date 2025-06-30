import numpy as np

from dsp_sm.models.hmm_classifier import decision_feature_names, softmax_rows


def test_softmax_rows_converts_log_scores_to_probabilities() -> None:
    probabilities = softmax_rows(np.asarray([[0.0, 0.0], [0.0, 2.0]]))

    np.testing.assert_allclose(probabilities[0], [0.5, 0.5])
    assert probabilities[1, 1] > probabilities[1, 0]


def test_decision_feature_names_match_hmm_mlp_inputs() -> None:
    assert decision_feature_names() == ["logP_HC", "logP_PD", "logP_diff", "p_PD"]


def test_hmm_classifier_fits_when_hmmlearn_is_available() -> None:
    pytest = __import__("pytest")
    pytest.importorskip("hmmlearn")

    from dsp_sm.models.hmm_classifier import GaussianHMMClassifier
    from dsp_sm.training.sequences import SequenceRecord

    rng = np.random.default_rng(42)
    records = []
    for label, offset in [(0, -1.0), (1, 1.0)]:
        for index in range(3):
            frames = rng.normal(loc=offset, scale=0.1, size=(12, 2)).astype(np.float32)
            records.append(
                SequenceRecord(
                    sample_id=f"{label}_{index}",
                    label=label,
                    folder="HC_AH" if label == 0 else "PD_AH",
                    path=None,
                    frames=frames,
                )
            )

    classifier = GaussianHMMClassifier(n_components=2, n_iter=10, random_state=42)
    summary = classifier.fit(records)
    predictions = classifier.predict(records)

    assert summary.labels == (0, 1)
    assert predictions.shape == (6,)

