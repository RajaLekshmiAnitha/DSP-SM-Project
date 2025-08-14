import numpy as np

from dsp_sm.inference.predictor import ModelArtifactPredictor


class DummyScaler:
    def transform(self, values):
        return np.asarray(values, dtype=np.float32) + 1.0


class DummyClassifier:
    def predict(self, values):
        assert values.shape == (1, 2)
        return np.asarray([1])

    def predict_proba(self, values):
        assert values.shape == (1, 2)
        return np.asarray([[0.25, 0.75]])


def test_predict_features_returns_serializable_result(tmp_path) -> None:
    predictor = ModelArtifactPredictor(
        classifier=DummyClassifier(),
        scaler=DummyScaler(),
        feature_names=("f1", "f2"),
        feature_set="combined",
        model_path=tmp_path / "model.joblib",
    )

    result = predictor.predict_features([1.0, 2.0], sample_id="sample")

    assert result.predicted_label == 1
    assert result.predicted_name == "PD"
    assert result.probabilities == {"HC": 0.25, "PD": 0.75}
    assert result.to_dict()["sample_id"] == "sample"


def test_predict_features_rejects_wrong_width(tmp_path) -> None:
    predictor = ModelArtifactPredictor(
        classifier=DummyClassifier(),
        scaler=DummyScaler(),
        feature_names=("f1", "f2"),
        feature_set="combined",
        model_path=tmp_path / "model.joblib",
    )

    try:
        predictor.predict_features([1.0])
    except ValueError as exc:
        assert "Feature vector length" in str(exc)
    else:
        raise AssertionError("Expected width validation error")
