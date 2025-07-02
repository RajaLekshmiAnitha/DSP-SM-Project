"""Sweep GMM component counts for the LPC sequence baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_gmm_baseline import train_gmm_baseline


def sweep_components(
    feature_root: Path,
    output_json: Path,
    min_components: int,
    max_components: int,
    covariance_type: str,
    max_iter: int,
    reg_covar: float,
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    results = []
    detail_root = output_json.parent / "gmm_component_sweep"
    for n_components in range(min_components, max_components + 1):
        payload = train_gmm_baseline(
            feature_root=feature_root,
            output_json=detail_root / f"k_{n_components}.json",
            decision_output=None,
            model_output=None,
            n_components=n_components,
            covariance_type=covariance_type,
            max_iter=max_iter,
            reg_covar=reg_covar,
            test_size=test_size,
            random_state=random_state,
        )
        result = {
            "n_components": n_components,
            "accuracy": payload["metrics"]["accuracy"],
            "confusion_matrix": payload["metrics"]["confusion_matrix"],
        }
        results.append(result)

    best = max(results, key=lambda item: (item["accuracy"], -item["n_components"]))
    summary = {
        "model": "class_conditional_gaussian_mixture_sweep",
        "feature_root": str(feature_root),
        "min_components": min_components,
        "max_components": max_components,
        "covariance_type": covariance_type,
        "max_iter": max_iter,
        "reg_covar": reg_covar,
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
        "--feature-root",
        type=Path,
        default=Path("data/processed/lpc_features"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/results/gmm_component_sweep.json"),
    )
    parser.add_argument("--min-components", type=int, default=1)
    parser.add_argument("--max-components", type=int, default=11)
    parser.add_argument("--covariance-type", default="diag")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--reg-covar", type=float, default=1e-6)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = sweep_components(
        feature_root=args.feature_root,
        output_json=args.output_json,
        min_components=args.min_components,
        max_components=args.max_components,
        covariance_type=args.covariance_type,
        max_iter=args.max_iter,
        reg_covar=args.reg_covar,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    for result in summary["results"]:
        print(
            f"K={result['n_components']} "
            f"accuracy={result['accuracy']:.4f} "
            f"confusion_matrix={result['confusion_matrix']}"
        )
    print(
        f"best_k={summary['best']['n_components']} "
        f"best_accuracy={summary['best']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
