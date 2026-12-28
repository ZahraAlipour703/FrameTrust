from __future__ import annotations

import io
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from download_sub_jhmdb import _member_parts, safe_extract_tar


def _write_tar(path: Path, name: str, payload: bytes = b"sample") -> None:
    with tarfile.open(path, "w") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))


def test_tar_member_paths_are_posix_relative_paths():
    assert _member_parts("Rename_Images/wave/clip/00001.png") == (
        "Rename_Images", "wave", "clip", "00001.png"
    )
    with pytest.raises(ValueError, match="Unsafe"):
        _member_parts("../outside.txt")
    with pytest.raises(ValueError, match="Unsafe"):
        _member_parts("/absolute/path")


def test_safe_extract_tar_extracts_regular_file(tmp_path):
    archive = tmp_path / "normal.tar"
    _write_tar(archive, "Rename_Images/wave/clip/00001.png", b"frame")
    destination = tmp_path / "dataset"

    safe_extract_tar(archive, destination)

    output = destination / "Rename_Images" / "wave" / "clip" / "00001.png"
    assert output.read_bytes() == b"frame"


def test_safe_extract_tar_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.tar"
    _write_tar(archive, "../outside.txt")
    destination = tmp_path / "dataset"

    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_tar(archive, destination)
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_tar_rejects_symbolic_links(tmp_path):
    archive = tmp_path / "link.tar"
    with tarfile.open(archive, "w") as tar:
        link = tarfile.TarInfo("Rename_Images/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        tar.addfile(link)
    with pytest.raises(ValueError, match="Links/devices"):
        safe_extract_tar(archive, tmp_path / "dataset")
