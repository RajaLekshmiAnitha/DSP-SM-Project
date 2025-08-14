"""Train and evaluate class-conditional GMMs on LPC feature sequences."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib

from dsp_sm.evaluation.metrics import classification_summary
from dsp_sm.models.gmm_classifier import (
    ClassConditionalGMMClassifier,
    decision_feature_names,
)
from dsp_sm.training.sequences import (
    fit_frame_scaler,
    labels_for,
    load_lpc_sequence_records,
    stratified_split,
    transform_records,
    validate_consistent_feature_dim,
)


def train_gmm_baseline(
    feature_root: Path,
    output_json: Path,
    decision_output: Path | None,
    model_output: Path | None,
    n_components: int,
    covariance_type: str,
    max_iter: int,
    reg_covar: float,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    records = load_lpc_sequence_records(feature_root)
    feature_dim = validate_consistent_feature_dim(records)
    split = stratified_split(records, test_size=test_size, random_state=random_state)

    scaler = fit_frame_scaler(split.train)
    train_records = transform_records(split.train, scaler)
    test_records = transform_records(split.test, scaler)

    classifier = ClassConditionalGMMClassifier(
        n_components=n_components,
        covariance_type=covariance_type,
        max_iter=max_iter,
        reg_covar=reg_covar,
        random_state=random_state,
    )
    fit_summary = classifier.fit(train_records)
    y_true = labels_for(test_records)
    y_pred = classifier.predict(test_records)

    metrics = classification_summary(y_true, y_pred)
    scores = classifier.score_matrix(test_records)
    payload = {
        "model": "class_conditional_gaussian_mixture",
        "feature_root": str(feature_root),
        "feature_dim": feature_dim,
        "n_components": n_components,
        "covariance_type": covariance_type,
        "max_iter": max_iter,
        "reg_covar": reg_covar,
        "test_size": test_size,
        "random_state": random_state,
        "records": len(records),
        "train_records": len(train_records),
        "test_records": len(test_records),
        "fit_summary": {
            "labels": list(fit_summary.labels),
            "sequence_counts": fit_summary.sequence_counts,
            "frame_counts": fit_summary.frame_counts,
            "n_features": fit_summary.n_features,
        },
        "metrics": metrics,
        "test_average_log_likelihood_shape": list(scores.shape),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    if decision_output is not None:
        write_decision_features(
            decision_output,
            classifier,
            train_records,
            test_records,
        )

    if model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"classifier": classifier, "scaler": scaler}, model_output)

    return payload


def write_decision_features(
    path: Path,
    classifier: ClassConditionalGMMClassifier,
    train_records: tuple,
    test_records: tuple,
) -> None:
    """Write GMM-derived MLP input features for train/test records."""

    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["split", "sample_id", *decision_feature_names(), "label"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for split_name, records in (("train", train_records), ("test", test_records)):
            features = classifier.decision_features(records)
            for record, feature_row in zip(records, features, strict=True):
                writer.writerow(
                    [
                        split_name,
                        record.sample_id,
                        *[float(value) for value in feature_row],
                        int(record.label),
                    ]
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
        default=Path("reports/results/gmm_baseline_metrics.json"),
        help="Path for the JSON metrics report.",
    )
    parser.add_argument(
        "--decision-output",
        type=Path,
        default=Path("data/processed/gmm_mlp_input.csv"),
        help="Path for GMM-derived train/test MLP features.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/gmm_baseline.joblib"),
        help="Path for the fitted scaler and GMM bank.",
    )
    parser.add_argument("--n-components", type=int, default=4)
    parser.add_argument("--covariance-type", default="diag")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--reg-covar", type=float, default=1e-6)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-decision-output", action="store_true")
    parser.add_argument("--no-model-output", action="store_true")
    args = parser.parse_args()

    try:
        payload = train_gmm_baseline(
            feature_root=args.feature_root,
            output_json=args.output_json,
            decision_output=None if args.no_decision_output else args.decision_output,
            model_output=None if args.no_model_output else args.model_output,
            n_components=args.n_components,
            covariance_type=args.covariance_type,
            max_iter=args.max_iter,
            reg_covar=args.reg_covar,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"accuracy={payload['metrics']['accuracy']:.4f}")
    print(f"confusion_matrix={payload['metrics']['confusion_matrix']}")
    print(f"train_records={payload['train_records']}")
    print(f"test_records={payload['test_records']}")


if __name__ == "__main__":
    main()
