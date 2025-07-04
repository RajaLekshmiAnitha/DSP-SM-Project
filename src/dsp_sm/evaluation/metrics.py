"""Evaluation helpers shared by model training scripts."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from dsp_sm.config import LABEL_NAMES


def classification_summary(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    labels: tuple[int, ...] = tuple(sorted(LABEL_NAMES)),
) -> dict[str, object]:
    """Return serializable accuracy, confusion matrix, and class report."""

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    true = np.asarray(list(y_true), dtype=np.int64)
    pred = np.asarray(list(y_pred), dtype=np.int64)
    target_names = [LABEL_NAMES.get(label, str(label)) for label in labels]
    return {
        "accuracy": float(accuracy_score(true, pred)),
        "confusion_matrix": confusion_matrix(true, pred, labels=labels).tolist(),
        "classification_report": classification_report(
            true,
            pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }

