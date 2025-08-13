"""Train an optional Keras RNN baseline on padded LPC sequences."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from dsp_sm.evaluation.metrics import classification_summary
from dsp_sm.models.rnn_classifier import KerasRNNClassifier, tensorflow_backend_status
from dsp_sm.training.rnn_sequences import prepare_rnn_sequence_split


def train_rnn_baseline(
    feature_root: Path,
    output_json: Path,
    model_output: Path | None,
    scaler_output: Path | None,
    rnn_type: str,
    units: int,
    dense_units: int,
    dropout: float,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    validation_split: float,
    max_frames: int | None,
    test_size: float,
    random_state: int,
    require_tensorflow: bool = False,
) -> dict[str, Any]:
    split = prepare_rnn_sequence_split(
        feature_root,
        test_size=test_size,
        random_state=random_state,
        max_frames=max_frames,
    )
    backend = tensorflow_backend_status()
    payload: dict[str, Any] = {
        "model": "keras_rnn_classifier",
        "status": "prepared",
        "feature_root": str(feature_root),
        "tensorflow_backend": backend,
        "rnn_type": rnn_type,
        "units": units,
        "dense_units": dense_units,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation_split": validation_split,
        "max_frames": split.max_frames,
        "feature_dim": split.feature_dim,
        "test_size": test_size,
        "random_state": random_state,
        "records": split.train.n_records + split.test.n_records,
        "train_records": split.train.n_records,
        "test_records": split.test.n_records,
        "train_tensor_shape": list(split.train.values.shape),
        "test_tensor_shape": list(split.test.values.shape),
        "train_ids": list(split.train.sample_ids),
        "test_ids": list(split.test.sample_ids),
        "source_summary": split.source_summary,
    }

    if not backend["available"]:
        payload.update(
            {
                "status": "skipped",
                "reason": backend["reason"],
                "metrics": None,
            }
        )
        write_json(output_json, payload)
        if require_tensorflow:
            raise RuntimeError(str(backend["reason"]))
        return payload

    classifier = KerasRNNClassifier(
        rnn_type=rnn_type,
        units=units,
        dense_units=dense_units,
        dropout=dropout,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    fit_summary = classifier.fit(
        split.train.values,
        split.train.labels,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
    )
    y_pred = classifier.predict(split.test.values)
    probabilities = classifier.predict_proba(split.test.values)
    metrics = classification_summary(split.test.labels, y_pred)
    payload.update(
        {
            "status": "trained",
            "fit_summary": {
                "input_shape": list(fit_summary.input_shape),
                "rnn_type": fit_summary.rnn_type,
                "units": fit_summary.units,
                "dense_units": fit_summary.dense_units,
                "dropout": fit_summary.dropout,
                "epochs": fit_summary.epochs,
                "batch_size": fit_summary.batch_size,
                "history": fit_summary.history,
            },
            "metrics": metrics,
            "test_probability_shape": list(probabilities.shape),
        }
    )
    write_json(output_json, payload)

    if model_output is not None:
        assert classifier.model_ is not None
        model_output.parent.mkdir(parents=True, exist_ok=True)
        classifier.model_.save(model_output)

    if scaler_output is not None:
        import joblib

        scaler_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": split.scaler,
                "max_frames": split.max_frames,
                "feature_dim": split.feature_dim,
            },
            scaler_output,
        )

    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a deterministic JSON payload."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/lpc_features"),
        help="Directory containing generated LPC CSV feature folders.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/results/rnn_baseline_status.json"),
        help="Path for the RNN status or metrics JSON.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/rnn_baseline.keras"),
        help="Path for the trained Keras model when TensorFlow is available.",
    )
    parser.add_argument(
        "--scaler-output",
        type=Path,
        default=Path("models/rnn_sequence_scaler.joblib"),
        help="Path for the fitted sequence scaler metadata.",
    )
    parser.add_argument("--rnn-type", choices=("lstm", "gru"), default="lstm")
    parser.add_argument("--units", type=int, default=16)
    parser.add_argument("--dense-units", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--require-tensorflow", action="store_true")
    parser.add_argument("--no-model-output", action="store_true")
    parser.add_argument("--no-scaler-output", action="store_true")
    args = parser.parse_args()

    try:
        payload = train_rnn_baseline(
            feature_root=args.feature_root,
            output_json=args.output_json,
            model_output=None if args.no_model_output else args.model_output,
            scaler_output=None if args.no_scaler_output else args.scaler_output,
            rnn_type=args.rnn_type,
            units=args.units,
            dense_units=args.dense_units,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.validation_split,
            max_frames=args.max_frames,
            test_size=args.test_size,
            random_state=args.random_state,
            require_tensorflow=args.require_tensorflow,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"status={payload['status']}")
    print(f"tensorflow_available={payload['tensorflow_backend']['available']}")
    print(f"train_tensor_shape={payload['train_tensor_shape']}")
    print(f"test_tensor_shape={payload['test_tensor_shape']}")
    if payload["metrics"] is not None:
        print(f"accuracy={payload['metrics']['accuracy']:.4f}")
        print(f"confusion_matrix={payload['metrics']['confusion_matrix']}")
    elif payload.get("reason"):
        print(f"reason={payload['reason']}")


if __name__ == "__main__":
    main()
