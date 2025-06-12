"""Download the public Figshare voice dataset used by the project."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetFile:
    name: str
    url: str
    md5: str


FIGSHARE_FILES = (
    DatasetFile(
        name="Demographics_age_sex.xlsx",
        url="https://ndownloader.figshare.com/files/41836707",
        md5="15bfde0fcb441c55dcd2fc3138c3a672",
    ),
    DatasetFile(
        name="PD_AH.zip",
        url="https://ndownloader.figshare.com/files/41836710",
        md5="2e525e419abdad509e5cbf201e30ef36",
    ),
    DatasetFile(
        name="HC_AH.zip",
        url="https://ndownloader.figshare.com/files/41836713",
        md5="55fd33d365380372dcfbae4f7f520246",
    ),
)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(file_spec: DatasetFile, target_dir: Path) -> Path:
    target_path = target_dir / file_spec.name
    if not target_path.exists():
        urllib.request.urlretrieve(file_spec.url, target_path)

    actual_md5 = md5sum(target_path)
    if actual_md5 != file_spec.md5:
        msg = (
            f"MD5 mismatch for {target_path}: expected {file_spec.md5}, "
            f"got {actual_md5}"
        )
        raise ValueError(msg)
    return target_path


def extract_archives(target_dir: Path) -> None:
    for archive_name in ("HC_AH.zip", "PD_AH.zip"):
        archive_path = target_dir / archive_name
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(target_dir)


def download_dataset(target_dir: Path, extract: bool = True) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded = [download_file(file_spec, target_dir) for file_spec in FIGSHARE_FILES]
    if extract:
        extract_archives(target_dir)
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("data/raw/PD_DATASET"),
        help="Directory where the Figshare files should be stored.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download and verify files without extracting zip archives.",
    )
    args = parser.parse_args()

    files = download_dataset(args.target_dir, extract=not args.no_extract)
    for path in files:
        print(f"verified {path}")


if __name__ == "__main__":
    main()

