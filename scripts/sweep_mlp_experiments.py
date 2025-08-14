"""Run a small MLP experiment grid over acoustic feature sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_mlp_baseline import FEATURE_SETS, train_mlp_baseline

from dsp_sm.models.mlp_classifier import hidden_layer_spec, parse_hidden_layers

DEFAULT_HIDDEN_LAYER_SPECS = ("8", "16", "32", "16,8", "32,16")
DEFAULT_FEATURE_SETS = (
    "combined",
    "hmm-decisions",
    "gmm-decisions",
    "hmm-gmm-decisions",
    "combined-hmm-gmm",
)


def sweep_mlp_experiments(
    feature_sets: tuple[str, ...],
    hidden_layer_specs: tuple[str, ...],
    combined_csv: Path,
    hmm_decision_csv: Path,
    gmm_decision_csv: Path,
    split_source: Path | None,
    output_json: Path,
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    """Train a compact MLP grid and write a summary JSON."""

    detail_root = output_json.parent / "mlp_experiments"
    results = []
    for feature_set in feature_sets:
        for spec in hidden_layer_specs:
            hidden_layers = parse_hidden_layers(spec)
            layer_slug = hidden_layer_spec(hidden_layers).replace(",", "_")
            detail_path = detail_root / f"{feature_set}_{layer_slug}.json"
            payload = train_mlp_baseline(
                feature_set=feature_set,
                combined_csv=combined_csv,
                hmm_decision_csv=hmm_decision_csv,
                gmm_decision_csv=gmm_decision_csv,
                split_source=split_source,
                output_json=detail_path,
                model_output=None,
                hidden_layers=hidden_layers,
                alpha=alpha,
                learning_rate_init=learning_rate_init,
                max_iter=max_iter,
                test_size=test_size,
                random_state=random_state,
            )
            results.append(
                {
                    "feature_set": feature_set,
                    "feature_dim": payload["feature_dim"],
                    "hidden_layer_sizes": payload["hidden_layer_sizes"],
                    "accuracy": payload["metrics"]["accuracy"],
                    "confusion_matrix": payload["metrics"]["confusion_matrix"],
                    "n_iter": payload["fit_summary"]["n_iter"],
                    "loss": payload["fit_summary"]["loss"],
                }
            )

    best = max(
        results,
        key=lambda row: (
            row["accuracy"],
            -len(row["hidden_layer_sizes"]),
            -row["feature_dim"],
        ),
    )
    summary = {
        "model": "sklearn_mlp_classifier_sweep",
        "feature_sets": list(feature_sets),
        "hidden_layer_specs": list(hidden_layer_specs),
        "alpha": alpha,
        "learning_rate_init": learning_rate_init,
        "max_iter": max_iter,
        "test_size": test_size,
        "random_state": random_state,
        "results": results,
        "best": best,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=FEATURE_SETS,
        default=list(DEFAULT_FEATURE_SETS),
    )
    parser.add_argument(
        "--hidden-layer-specs",
        nargs="+",
        default=list(DEFAULT_HIDDEN_LAYER_SPECS),
    )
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
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/results/mlp_experiment_summary.json"),
    )
    parser.add_argument("--alpha", type=float, default=0.0001)
    parser.add_argument("--learning-rate-init", type=float, default=0.001)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = sweep_mlp_experiments(
        feature_sets=tuple(args.feature_sets),
        hidden_layer_specs=tuple(args.hidden_layer_specs),
        combined_csv=args.combined_csv,
        hmm_decision_csv=args.hmm_decision_csv,
        gmm_decision_csv=args.gmm_decision_csv,
        split_source=None if args.no_split_source else args.split_source,
        output_json=args.output_json,
        alpha=args.alpha,
        learning_rate_init=args.learning_rate_init,
        max_iter=args.max_iter,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    for result in summary["results"]:
        layers = hidden_layer_spec(result["hidden_layer_sizes"])
        print(
            f"{result['feature_set']} layers={layers} "
            f"accuracy={result['accuracy']:.4f} "
            f"confusion_matrix={result['confusion_matrix']}"
        )
    best_layers = hidden_layer_spec(summary["best"]["hidden_layer_sizes"])
    print(
        f"best_feature_set={summary['best']['feature_set']} "
        f"best_layers={best_layers} "
        f"best_accuracy={summary['best']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
