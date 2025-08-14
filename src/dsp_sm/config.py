"""Shared project configuration constants and lightweight settings objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_RANDOM_SEED = 42
EXPECTED_SAMPLE_RATE_HZ = 8000
LABEL_HEALTHY = 0
LABEL_PARKINSON = 1
LABEL_NAMES = {
    LABEL_HEALTHY: "HC",
    LABEL_PARKINSON: "PD",
}


@dataclass(frozen=True)
class AudioSettings:
    """Audio defaults recovered from the source notebook and report."""

    expected_sample_rate_hz: int = EXPECTED_SAMPLE_RATE_HZ
    pre_emphasis: float = 0.97
    trim_top_db: int = 20
    frame_length_ms: int = 20
    frame_shift_ms: int = 10


@dataclass(frozen=True)
class LpcSettings:
    """LPC-family feature defaults."""

    order: int = 12
    lpcc_count: int = 13
    formant_count: int = 3

    @property
    def frame_feature_count(self) -> int:
        """Return 12 LPC + 12 LPCC + 3 formants + 3 bandwidths."""

        return self.order + (self.lpcc_count - 1) + (2 * self.formant_count)


@dataclass(frozen=True)
class ProjectPaths:
    """Conventional local paths used by scripts and examples."""

    root: Path
    data_raw: Path
    data_processed: Path
    models: Path
    reports: Path

    @classmethod
    def from_root(cls, root: Path | str) -> "ProjectPaths":
        project_root = Path(root)
        return cls(
            root=project_root,
            data_raw=project_root / "data" / "raw",
            data_processed=project_root / "data" / "processed",
            models=project_root / "models",
            reports=project_root / "reports",
        )

