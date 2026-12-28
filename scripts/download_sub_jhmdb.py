#!/usr/bin/env python3
"""Download and prepare Sub-JHMDB images and MMPose annotations locally.

The script downloads the public image archive referenced by MMPose and the
matching six-split annotation archive. It validates tar members before
extracting and never writes dataset media or annotations into the repository's
tracked source tree when using the default data/external location.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

IMAGES_URL = "https://files.is.tue.mpg.de/jhmdb/Rename_Images.tar.gz"
ANNOTATIONS_URL = "https://download.openmmlab.com/mmpose/datasets/jhmdb_annotations.tar"
EXPECTED_ANNOTATIONS = {
    f"Sub{split}_{subset}.json"
    for split in (1, 2, 3)
    for subset in ("train", "test")
}


def download_file(url: str, destination: Path, timeout: int = 60) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FrameTrust-SubJHMDB-preparation/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            total = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            with partial.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        percent = 100.0 * downloaded / total
                        print(
                            f"\\r{destination.name}: {downloaded / (1024**2):.1f} MB "
                            f"({percent:.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\\r{destination.name}: {downloaded / (1024**2):.1f} MB",
                            end="",
                            flush=True,
                        )
            print()
        if partial.stat().st_size == 0:
            raise RuntimeError(f"Downloaded archive is empty: {url}")
        partial.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url}. Check access to the dataset host or "
            f"download the archive manually and pass its path. Original error: {exc}"
        ) from exc


def _member_parts(name: str) -> tuple[str, ...]:
    # Tar headers use POSIX separators, including on Windows.
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe tar archive member path: {name!r}")
    if any(":" in part for part in path.parts[:1]):
        raise ValueError(f"Drive-qualified tar archive member path rejected: {name!r}")
    return path.parts


def safe_extract_tar(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive_path, mode="r:*") as archive:
        for member in archive.getmembers():
            parts = _member_parts(member.name)
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(
                    f"Links/devices are not allowed in dataset archive: {member.name!r}"
                )
            target = root.joinpath(*parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Tar member escapes extraction root: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read archive member {member.name!r}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)


def locate_images_dir(extraction_root: Path) -> Path:
    candidates = [path for path in extraction_root.rglob("Rename_Images") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(
            f"No Rename_Images directory found under {extraction_root}. "
            "The downloaded image archive may not have the expected layout."
        )
    if len(candidates) > 1:
        candidates.sort(key=lambda path: (len(path.parts), str(path)))
    return candidates[0]


def install_annotations(extraction_root: Path, destination: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for path in extraction_root.rglob("Sub*_*.json"):
        if path.name in EXPECTED_ANNOTATIONS and path.is_file():
            found[path.name] = path
    missing = EXPECTED_ANNOTATIONS - set(found)
    if missing:
        raise FileNotFoundError(
            "The annotation archive is missing expected files: " + ", ".join(sorted(missing))
        )
    destination.mkdir(parents=True, exist_ok=True)
    installed = []
    for name in sorted(EXPECTED_ANNOTATIONS):
        target = destination / name
        shutil.copy2(found[name], target)
        installed.append(target)
    return installed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/external/Sub_JHMDB"))
    parser.add_argument("--download-dir", type=Path, default=Path("data/external/_downloads"))
    parser.add_argument("--images-url", default=IMAGES_URL)
    parser.add_argument("--annotations-url", default=ANNOTATIONS_URL)
    parser.add_argument("--images-archive", type=Path, default=None)
    parser.add_argument("--annotations-archive", type=Path, default=None)
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-annotations", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    dataset_root = args.dataset_root.expanduser().resolve()
    download_dir = args.download_dir.expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)

    image_dir = dataset_root / "Rename_Images"
    if not args.skip_images:
        if not image_dir.is_dir() or args.force_extract:
            image_archive = (
                args.images_archive.expanduser().resolve()
                if args.images_archive else download_dir / "Rename_Images.tar.gz"
            )
            if args.images_archive is None and not image_archive.is_file():
                download_file(args.images_url, image_archive)
            if not image_archive.is_file():
                raise FileNotFoundError(f"Image archive not found: {image_archive}")
            temporary = dataset_root / "_extract_images"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            print(f"Extracting images safely into {temporary} ...", flush=True)
            safe_extract_tar(image_archive, temporary)
            extracted_images = locate_images_dir(temporary)
            if image_dir.exists():
                shutil.rmtree(image_dir)
            shutil.move(str(extracted_images), str(image_dir))
            shutil.rmtree(temporary, ignore_errors=True)
        else:
            print(f"Using existing image tree: {image_dir}")

    annotation_dir = dataset_root / "annotations"
    existing_annotations = {
        path.name for path in annotation_dir.glob("Sub[123]_[a-z]*.json")
    } if annotation_dir.is_dir() else set()
    if not args.skip_annotations:
        if not EXPECTED_ANNOTATIONS.issubset(existing_annotations) or args.force_extract:
            annotation_archive = (
                args.annotations_archive.expanduser().resolve()
                if args.annotations_archive else download_dir / "jhmdb_annotations.tar"
            )
            if args.annotations_archive is None and not annotation_archive.is_file():
                download_file(args.annotations_url, annotation_archive)
            if not annotation_archive.is_file():
                raise FileNotFoundError(f"Annotation archive not found: {annotation_archive}")
            temporary = dataset_root / "_extract_annotations"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            print(f"Extracting annotations safely into {temporary} ...", flush=True)
            safe_extract_tar(annotation_archive, temporary)
            installed = install_annotations(temporary, annotation_dir)
            shutil.rmtree(temporary, ignore_errors=True)
            print(f"Installed {len(installed)} annotation JSON files.")
        else:
            print(f"Using existing annotation files: {annotation_dir}")

    missing_components = []
    if not args.skip_images and not image_dir.is_dir():
        missing_components.append(str(image_dir))
    if not args.skip_annotations:
        missing = EXPECTED_ANNOTATIONS - {
            path.name for path in annotation_dir.glob("Sub[123]_[a-z]*.json")
        }
        if missing:
            missing_components.append("missing annotation files: " + ", ".join(sorted(missing)))
    if missing_components:
        raise RuntimeError("Dataset preparation incomplete: " + "; ".join(missing_components))

    print("\\nSub-JHMDB preparation complete.")
    print(f"Dataset root: {dataset_root}")
    if image_dir.is_dir():
        print(f"Image folders: {sum(1 for p in image_dir.rglob('*') if p.is_dir())}")
        print(f"Image files: {sum(1 for p in image_dir.rglob('*.png') if p.is_file())}")
    if annotation_dir.is_dir():
        print("Annotation JSON:", ", ".join(sorted(p.name for p in annotation_dir.glob("Sub[123]_[a-z]*.json"))))
    print("No dataset files were added to Git.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
