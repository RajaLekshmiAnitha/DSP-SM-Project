from dsp_sm.evaluation.metrics import classification_summary


def test_classification_summary_is_serializable() -> None:
    summary = classification_summary([0, 0, 1, 1], [0, 1, 1, 1])

    assert summary["accuracy"] == 0.75
    assert summary["confusion_matrix"] == [[1, 1], [0, 2]]
    assert summary["classification_report"]["HC"]["support"] == 2.0

