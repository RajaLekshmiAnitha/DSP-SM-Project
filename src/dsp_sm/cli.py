"""Command-line entry point for the project DSP-SM package."""

from __future__ import annotations

from dsp_sm import __version__


def main() -> None:
    """Print a minimal package banner until workflow commands are added."""

    print(f"dsp-sm-parkinson-voice {__version__}")


if __name__ == "__main__":
    main()

