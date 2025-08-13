import numpy as np

from dsp_sm.models.rnn_classifier import tensorflow_backend_status


def test_tensorflow_backend_status_is_serializable() -> None:
    status = tensorflow_backend_status()

    assert isinstance(status["available"], bool)
    assert "version" in status
    assert "reason" in status


def test_rnn_classifier_validates_tensor_shape_before_fitting() -> None:
    from dsp_sm.models.rnn_classifier import KerasRNNClassifier

    classifier = KerasRNNClassifier()

    try:
        classifier.fit(np.ones((4, 2)), np.asarray([0, 0, 1, 1]))
    except RuntimeError:
        status = tensorflow_backend_status()
        assert status["available"] is False
    except ValueError as exc:
        assert "3-D sequence tensor" in str(exc)


def test_rnn_classifier_can_build_model_when_tensorflow_is_available() -> None:
    pytest = __import__("pytest")
    pytest.importorskip("tensorflow")

    from dsp_sm.models.rnn_classifier import KerasRNNClassifier

    classifier = KerasRNNClassifier(units=4, dense_units=2, random_state=42)
    model = classifier.build_model((5, 3))

    assert model.output_shape[-1] == 1
