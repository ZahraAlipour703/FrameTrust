#!/usr/bin/env python3
"""Download only the selected official-training Penn Action sequences.

The original Penn Action archive is fetched from the dataset project's public
download endpoint. Only the selected frame directories and matching MATLAB
labels are written to disk; no official-test sequence is extracted.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
import tarfile
from pathlib import Path, PurePosixPath
from typing import Iterable

OFFICIAL_URL = "https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz"
CHUNK_SIZE = 4 * 1024 * 1024


def download_file(url: str, destination: Path, timeout: int = 90) -> None:
    """Download an archive with HTTP Range resume support."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "FrameTrust-PennAction-preparation/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            append = offset > 0 and getattr(response, "status", None) == 206
            mode = "ab" if append else "wb"
            total_header = response.headers.get("Content-Length")
            total = int(total_header) + (offset if append else 0) if total_header else 0
            downloaded = offset if append else 0
            with partial.open(mode) as handle:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        print(
                            f"\rPenn_Action.tar.gz: {downloaded / (1024**3):.2f} / "
                            f"{total / (1024**3):.2f} GB ({100 * downloaded / total:.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\rPenn_Action.tar.gz: {downloaded / (1024**3):.2f} GB",
                            end="",
                            flush=True,
                        )
            print()
        if partial.stat().st_size == 0:
            raise RuntimeError("The Penn Action archive download returned an empty file.")
        partial.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Could not download the official Penn Action archive from {url}. "
            f"A partial download is retained at {partial} for resume. "
            f"Original error: {exc}"
        ) from exc


def _safe_parts(member_name: str) -> tuple[str, ...]:
    normalized = member_name.replace("\\", "/")
    path = PurePosixPath(normalized)
    parts = tuple(part for part in path.parts if part not in {"", ".", "/"})
    if path.is_absolute() or not parts or any(part == ".." for part in parts):
        raise ValueError(f"Unsafe Penn Action tar member path: {member_name!r}")
    if ":" in parts[0]:
        raise ValueError(f"Drive-qualified tar member path rejected: {member_name!r}")
    return parts


def _selected_target(parts: tuple[str, ...], selected: set[str]) -> Path | None:
    for index, component in enumerate(parts):
        if component == "frames" and len(parts) >= index + 3:
            sequence = parts[index + 1].zfill(4)
            if sequence in selected and len(parts[index + 2:]) == 1:
                filename = parts[index + 2]
                if filename.lower().endswith(".jpg"):
                    return Path("frames") / sequence / filename
        if component == "labels" and len(parts) >= index + 2:
            filename = parts[index + 1]
            if filename.lower().endswith(".mat"):
                sequence = Path(filename).stem.zfill(4)
                if sequence in selected and len(parts[index + 2:]) == 0:
                    return Path("labels") / f"{sequence}.mat"
    return None


def extract_selected_sequences(
    archive_path: Path,
    dataset_root: Path,
    selected_sequences: Iterable[str],
) -> dict[str, int]:
    """Stream the archive and safely extract only selected frames and labels."""
    selected = {str(sequence).zfill(4) for sequence in selected_sequences}
    if not selected:
        raise ValueError("No Penn Action sequence IDs were supplied.")
    dataset_root.mkdir(parents=True, exist_ok=True)
    counts = {sequence: 0 for sequence in selected}
    seen_labels: set[str] = set()
    root = dataset_root.resolve()

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            parts = _safe_parts(member.name)
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(
                    f"Links and device files are not allowed in Penn Action archive: {member.name!r}"
                )
            target_relative = _selected_target(parts, selected)
            if target_relative is None or not member.isfile():
                continue
            target = root / target_relative
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Tar member escapes destination: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"Could not read tar member: {member.name!r}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if target_relative.parts[0] == "frames":
                counts[target_relative.parts[1]] += 1
            else:
                seen_labels.add(target_relative.stem)
    missing_labels = sorted(selected - seen_labels)
    no_frames = sorted(sequence for sequence, count in counts.items() if count == 0)
    if missing_labels or no_frames:
        raise FileNotFoundError(
            "Penn Action archive extraction is incomplete. "
            f"Missing labels: {missing_labels}; sequences without extracted frames: {no_frames}"
        )
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/pairwise_benefit_crossfit/run_metadata.json"),
        help="Tracked metadata identifying the exact 75-sequence training cohort.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/external/Penn_Action"),
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path("data/external/_downloads"),
    )
    parser.add_argument("--url", default=OFFICIAL_URL)
    parser.add_argument("--archive", type=Path, default=None)
    args = parser.parse_args()

    metadata_path = args.metadata.expanduser().resolve()
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Penn Action cohort metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected = [str(value).zfill(4) for value in metadata.get("selected_sequences", [])]
    base = [str(value).zfill(4) for value in metadata.get("base_sequences_reused", [])]
    if len(selected) != 75 or len(set(selected)) != 75:
        raise ValueError(f"Expected the tracked 75-sequence Penn cohort, found {len(selected)} IDs.")
    if len(base) != 30 or not set(base).issubset(selected):
        raise ValueError("Tracked metadata does not contain the expected 30-sequence base cohort.")

    dataset_root = args.dataset_root.expanduser().resolve()
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from penn_action_development import load_sequence  # noqa: E402

    # Reuse a complete local subset only after validating every clip's MATLAB
    # train flag and its exact annotated frame count.
    expected_labels = [dataset_root / "labels" / f"{sequence}.mat" for sequence in selected]
    expected_frames = [dataset_root / "frames" / sequence for sequence in selected]
    if all(path.is_file() for path in expected_labels) and all(
        path.is_dir() and any(path.glob("*.jpg")) for path in expected_frames
    ):
        try:
            for sequence in sorted(selected):
                load_sequence(dataset_root, sequence)
        except (FileNotFoundError, ValueError):
            pass
        else:
            print(f"Found and validated the complete local Penn Action training subset: {len(selected)} sequences.")
            return 0

    archive_path = (
        args.archive.expanduser().resolve()
        if args.archive else args.download_dir.expanduser().resolve() / "Penn_Action.tar.gz"
    )
    if args.archive is None and not archive_path.is_file():
        download_file(args.url, archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Penn Action archive not found: {archive_path}")

    # Remove only this selected subset so an earlier interrupted extraction
    # cannot leave stale extra frames behind.
    for sequence in selected:
        frame_dir = dataset_root / "frames" / sequence
        label_file = dataset_root / "labels" / f"{sequence}.mat"
        if frame_dir.exists():
            shutil.rmtree(frame_dir)
        label_file.unlink(missing_ok=True)

    print(
        f"Extracting only {len(selected)} Penn Action official-training sequences "
        f"({len(base)} source-cache and {len(selected) - len(base)} additional cohort IDs).",
        flush=True,
    )
    counts = extract_selected_sequences(archive_path, dataset_root, selected)
    print(f"Extracted {sum(counts.values())} JPEG frames and {len(selected)} MATLAB labels.")

    for index, sequence in enumerate(sorted(selected), start=1):
        data = load_sequence(dataset_root, sequence)
        print(
            f"[{index}/{len(selected)}] {sequence}: {len(data['frames'])} frames, "
            f"action={data['action']} (official train)",
            flush=True,
        )

    if args.archive is None:
        archive_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
