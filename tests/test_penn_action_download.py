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

from download_penn_action_subset import _safe_parts, _selected_target, extract_selected_sequences


def _write_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_safe_parts_rejects_traversal_and_absolute_paths():
    assert _safe_parts("Penn_Action/frames/0001/000001.jpg") == (
        "Penn_Action", "frames", "0001", "000001.jpg"
    )
    with pytest.raises(ValueError, match="Unsafe"):
        _safe_parts("../outside.txt")
    with pytest.raises(ValueError, match="Unsafe"):
        _safe_parts("/absolute/path")


def test_selected_target_ignores_sequences_outside_cohort():
    selected = {"0001"}
    assert str(_selected_target(
        ("Penn_Action", "frames", "0001", "000001.jpg"), selected
    )) == "frames/0001/000001.jpg"
    assert str(_selected_target(
        ("Penn_Action", "frames", "0002", "000001.jpg"), selected
    )) == "None"
    assert str(_selected_target(
        ("Penn_Action", "labels", "0001.mat"), selected
    )) == "labels/0001.mat"


def test_extract_selected_sequences_writes_only_requested_ids(tmp_path):
    archive = tmp_path / "penn.tar.gz"
    _write_tar(archive, {
        "Penn_Action/frames/0001/000001.jpg": b"frame-one",
        "Penn_Action/frames/0002/000001.jpg": b"frame-two",
        "Penn_Action/labels/0001.mat": b"label-one",
        "Penn_Action/labels/0002.mat": b"label-two",
    })
    output = tmp_path / "Penn_Action"
    counts = extract_selected_sequences(archive, output, ["0001"])

    assert counts == {"0001": 1}
    assert (output / "frames/0001/000001.jpg").read_bytes() == b"frame-one"
    assert (output / "labels/0001.mat").read_bytes() == b"label-one"
    assert not (output / "frames/0002").exists()
    assert not (output / "labels/0002.mat").exists()


def test_extract_selected_sequences_rejects_unsafe_tar_member(tmp_path):
    archive = tmp_path / "unsafe.tar.gz"
    _write_tar(archive, {
        "../outside.jpg": b"bad",
        "Penn_Action/frames/0001/000001.jpg": b"frame",
        "Penn_Action/labels/0001.mat": b"label",
    })
    with pytest.raises(ValueError, match="Unsafe"):
        extract_selected_sequences(archive, tmp_path / "Penn_Action", ["0001"])
    assert not (tmp_path / "outside.jpg").exists()
