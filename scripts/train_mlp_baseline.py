"""Train and evaluate an MLP on tabular acoustic feature sets."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib

from dsp_sm.evaluation.metrics import classification_summary
from dsp_sm.models.mlp_classifier import (
    SklearnMLPClassifier,
    hidden_layer_spec,
    parse_hidden_layers,
)
from dsp_sm.training.tabular import (
    TabularDataset,
    apply_split_assignments,
    load_decision_feature_table,
    load_split_assignments,
    load_wide_feature_table,
    merge_datasets_on_sample_id,
    split_tabular_dataset,
)

FEATURE_SETS = (
    "combined",
    "hmm-decisions",
    "gmm-decisions",
    "hmm-gmm-decisions",
    "combined-hmm-gmm",
)


def train_mlp_baseline(
    feature_set: str,
    combined_csv: Path,
    hmm_decision_csv: Path,
    gmm_decision_csv: Path,
    split_source: Path | None,
    output_json: Path,
    model_output: Path | None,
    hidden_layers: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    test_size: float,
    random_state: int,
) -> dict[str, Any]:
    dataset = load_mlp_dataset(
        feature_set=feature_set,
        combined_csv=combined_csv,
        hmm_decision_csv=hmm_decision_csv,
        gmm_decision_csv=gmm_decision_csv,
        split_source=split_source,
    )
    split = split_tabular_dataset(
        dataset,
        test_size=test_size,
        random_state=random_state,
    )

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(split.X_train)
    X_train = scaler.transform(split.X_train)
    X_test = scaler.transform(split.X_test)

    classifier = SklearnMLPClassifier(
        hidden_layer_sizes=hidden_layers,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit_summary = classifier.fit(X_train, split.y_train)

    y_pred = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)
    metrics = classification_summary(split.y_test, y_pred)
    payload = {
        "model": "sklearn_mlp_classifier",
        "feature_set": feature_set,
        "feature_dim": dataset.n_features,
        "feature_names": list(dataset.feature_names),
        "hidden_layer_sizes": list(hidden_layers),
        "alpha": alpha,
        "learning_rate_init": learning_rate_init,
        "max_iter": max_iter,
        "test_size": test_size,
        "random_state": random_state,
        "records": dataset.n_records,
        "train_records": len(split.train_ids),
        "test_records": len(split.test_ids),
        "train_ids": list(split.train_ids),
        "test_ids": list(split.test_ids),
        "fit_summary": {
            "classes": list(fit_summary.classes),
            "n_iter": fit_summary.n_iter,
            "loss": fit_summary.loss,
            "converged_before_max_iter": fit_summary.n_iter < max_iter,
        },
        "metrics": metrics,
        "test_probability_shape": list(probabilities.shape),
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    if model_output is not None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": classifier,
                "scaler": scaler,
                "feature_set": feature_set,
                "feature_names": dataset.feature_names,
            },
            model_output,
        )

    return payload


def load_mlp_dataset(
    feature_set: str,
    combined_csv: Path,
    hmm_decision_csv: Path,
    gmm_decision_csv: Path,
    split_source: Path | None,
) -> TabularDataset:
    """Load one supported MLP feature set."""

    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unsupported feature set: {feature_set}")

    combined = None
    hmm = None
    gmm = None
    if feature_set in {"combined", "combined-hmm-gmm"}:
        combined = load_wide_feature_table(combined_csv)
        if split_source is not None and split_source.exists():
            combined = apply_split_assignments(
                combined,
                load_split_assignments(split_source),
            )
    if feature_set in {"hmm-decisions", "hmm-gmm-decisions", "combined-hmm-gmm"}:
        hmm = load_decision_feature_table(hmm_decision_csv)
    if feature_set in {"gmm-decisions", "hmm-gmm-decisions", "combined-hmm-gmm"}:
        gmm = load_decision_feature_table(gmm_decision_csv)

    if feature_set == "combined":
        assert combined is not None
        return combined
    if feature_set == "hmm-decisions":
        assert hmm is not None
        return hmm
    if feature_set == "gmm-decisions":
        assert gmm is not None
        return gmm
    if feature_set == "hmm-gmm-decisions":
        assert hmm is not None and gmm is not None
        return merge_datasets_on_sample_id([hmm, gmm])

    assert combined is not None and hmm is not None and gmm is not None
    return merge_datasets_on_sample_id([combined, hmm, gmm])


def default_output_path(feature_set: str, hidden_layers: tuple[int, ...]) -> Path:
    """Return a stable JSON output path for a single MLP run."""

    layer_slug = hidden_layer_spec(hidden_layers).replace(",", "_")
    return Path("reports/results") / f"mlp_{feature_set}_{layer_slug}.json"


def default_model_path(feature_set: str, hidden_layers: tuple[int, ...]) -> Path:
    """Return a stable model artifact path for a single MLP run."""

    layer_slug = hidden_layer_spec(hidden_layers).replace(",", "_")
    return Path("models") / f"mlp_{feature_set}_{layer_slug}.joblib"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="combined")
    parser.add_argument(
        "--combined-csv",
        type=Path,
        default=Path("data/processed/combined_features.csv"),
    )
    parser.add_argument(
        "--hmm-decision-csv",
        type=Path,
        default=Path("data/processed/hmm_mlp_input.csv"),
    )
    parser.add_argument(
        "--gmm-decision-csv",
        type=Path,
        default=Path("data/processed/gmm_mlp_input.csv"),
    )
    parser.add_argument(
        "--split-source",
        type=Path,
        default=Path("data/processed/hmm_mlp_input.csv"),
    )
    parser.add_argument("--no-split-source", action="store_true")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--no-model-output", action="store_true")
    parser.add_argument("--hidden-layers", default="16")
    parser.add_argument("--alpha", type=float, default=0.0001)
    parser.add_argument("--learning-rate-init", type=float, default=0.001)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    hidden_layers = parse_hidden_layers(args.hidden_layers)
    output_json = args.output_json or default_output_path(
        args.feature_set,
        hidden_layers,
    )
    model_output = None
    if not args.no_model_output:
        model_output = args.model_output or default_model_path(
            args.feature_set,
            hidden_layers,
        )

    try:
        payload = train_mlp_baseline(
            feature_set=args.feature_set,
            combined_csv=args.combined_csv,
            hmm_decision_csv=args.hmm_decision_csv,
            gmm_decision_csv=args.gmm_decision_csv,
            split_source=None if args.no_split_source else args.split_source,
            output_json=output_json,
            model_output=model_output,
            hidden_layers=hidden_layers,
            alpha=args.alpha,
            learning_rate_init=args.learning_rate_init,
            max_iter=args.max_iter,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"feature_set={payload['feature_set']}")
    print(f"feature_dim={payload['feature_dim']}")
    print(f"hidden_layers={hidden_layer_spec(hidden_layers)}")
    print(f"accuracy={payload['metrics']['accuracy']:.4f}")
    print(f"confusion_matrix={payload['metrics']['confusion_matrix']}")
    print(f"train_records={payload['train_records']}")
    print(f"test_records={payload['test_records']}")


if __name__ == "__main__":
    main()
