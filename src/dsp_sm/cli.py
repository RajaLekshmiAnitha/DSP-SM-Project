"""Command-line entry point for the DSP-SM package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from dsp_sm import __version__
from dsp_sm.inference.predictor import predict_audio_file


def main(argv: Sequence[str] | None = None) -> None:
    """Run the package command-line interface."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(__version__)
        return
    if args.command == "predict":
        result = predict_audio_file(
            audio_path=args.audio_path,
            model_path=args.model_path,
            preprocess=not args.no_preprocess,
        )
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return

    parser.print_help()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""

    parser = argparse.ArgumentParser(
        prog="dsp-sm",
        description="DSP-SM Parkinson voice classification utilities.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("version", help="Print package version.")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Classify one sustained-vowel WAV file.",
    )
    predict_parser.add_argument("audio_path", type=Path)
    predict_parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/mlp_combined_8.joblib"),
        help="Path to a fitted joblib model artifact.",
    )
    predict_parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip pre-emphasis and silence trimming before feature extraction.",
    )
    return parser


if __name__ == "__main__":
    main()
