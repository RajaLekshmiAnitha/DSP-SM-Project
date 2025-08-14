import numpy as np

from dsp_sm.models.gmm_classifier import decision_feature_names


def test_decision_feature_names_match_gmm_mlp_inputs() -> None:
    assert decision_feature_names() == [
        "gmm_logP_HC",
        "gmm_logP_PD",
        "gmm_logP_diff",
    ]


def test_gmm_classifier_fits_when_sklearn_is_available() -> None:
    pytest = __import__("pytest")
    pytest.importorskip("sklearn")

    from dsp_sm.models.gmm_classifier import ClassConditionalGMMClassifier
    from dsp_sm.training.sequences import SequenceRecord

    rng = np.random.default_rng(42)
    records = []
    for label, offset in [(0, -1.0), (1, 1.0)]:
        for index in range(4):
            frames = rng.normal(loc=offset, scale=0.1, size=(20, 2)).astype(np.float32)
            records.append(
                SequenceRecord(
                    sample_id=f"{label}_{index}",
                    label=label,
                    folder="HC_AH" if label == 0 else "PD_AH",
                    path=None,
                    frames=frames,
                )
            )

    classifier = ClassConditionalGMMClassifier(n_components=2, random_state=42)
    summary = classifier.fit(records)
    predictions = classifier.predict(records)
    decision_features = classifier.decision_features(records)

    assert summary.labels == (0, 1)
    assert predictions.shape == (8,)
    assert decision_features.shape == (8, 3)
