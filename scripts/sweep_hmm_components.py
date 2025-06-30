"""Sweep HMM hidden-state counts for the LPC sequence baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_hmm_baseline import train_hmm_baseline


def sweep_components(
    feature_root: Path,
    output_json: Path,
    min_components: int,
    max_components: int,
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    results = []
    detail_root = output_json.parent / "hmm_component_sweep"
    for n_components in range(min_components, max_components + 1):
        payload = train_hmm_baseline(
            feature_root=feature_root,
            output_json=detail_root / f"k_{n_components}.json",
            decision_output=None,
            model_output=None,
            n_components=n_components,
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
        "model": "class_conditional_gaussian_hmm_sweep",
        "feature_root": str(feature_root),
        "min_components": min_components,
        "max_components": max_components,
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
        default=Path("reports/results/hmm_component_sweep.json"),
    )
    parser.add_argument("--min-components", type=int, default=2)
    parser.add_argument("--max-components", type=int, default=7)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = sweep_components(
        feature_root=args.feature_root,
        output_json=args.output_json,
        min_components=args.min_components,
        max_components=args.max_components,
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
