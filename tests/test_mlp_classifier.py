import numpy as np

from dsp_sm.models.mlp_classifier import hidden_layer_spec, parse_hidden_layers


def test_parse_hidden_layers_accepts_single_and_stacked_specs() -> None:
    assert parse_hidden_layers("16") == (16,)
    assert parse_hidden_layers("32, 16") == (32, 16)
    assert hidden_layer_spec((32, 16)) == "32,16"


def test_mlp_classifier_fits_when_sklearn_is_available() -> None:
    pytest = __import__("pytest")
    pytest.importorskip("sklearn")

    from dsp_sm.models.mlp_classifier import SklearnMLPClassifier

    X = np.asarray(
        [
            [-1.0, -1.0],
            [-0.8, -1.2],
            [1.0, 1.0],
            [1.2, 0.8],
        ],
        dtype=np.float32,
    )
    y = np.asarray([0, 0, 1, 1])

    classifier = SklearnMLPClassifier(
        hidden_layer_sizes=(4,),
        max_iter=300,
        random_state=42,
    )
    summary = classifier.fit(X, y)
    predictions = classifier.predict(X)
    probabilities = classifier.predict_proba(X)

    assert summary.classes == (0, 1)
    assert predictions.shape == (4,)
    assert probabilities.shape == (4, 2)
