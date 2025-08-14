from dsp_sm import __version__
from dsp_sm.config import LpcSettings


def test_package_version_is_defined() -> None:
    assert __version__ == "1.0.0"


def test_lpc_default_frame_feature_count_matches_source_notebook() -> None:
    assert LpcSettings().frame_feature_count == 30

