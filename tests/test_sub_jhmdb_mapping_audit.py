from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from sub_jhmdb_dataset import SubJHMDBSequence
from audit_sub_jhmdb_mapping import compare_mapping_errors


def test_mapping_audit_identifies_swapped_predictions_when_ground_truth_is_swapped():
    # The "direct" prediction channels are intentionally opposite to the labels.
    direct = np.zeros((1, 12, 2), dtype=float)
    for joint in range(12):
        direct[0, joint] = (10.0 + joint, 10.0 + joint)
    swap = np.asarray([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10])
    gt = direct[:, swap, :].copy()

    sequence = SubJHMDBSequence(
        sequence_id="brush_hair/clip_01",
        action="brush_hair",
        frame_paths=(Path("frame_00001.png"),),
        frame_ids=np.asarray([1]),
        image_sizes=np.asarray([[100, 100]], dtype=np.int32),
        gt_xy=gt,
        gt_vis=np.ones((1, 12), dtype=bool),
        bbox_xyxy=np.asarray([[0.0, 0.0, 99.0, 99.0]]),
    )
    result = compare_mapping_errors(sequence, direct, np.ones((1, 12)), frame_stride=1)
    assert result["swapped_mean_error_bbox_norm"] == 0.0
    assert result["direct_mean_error_bbox_norm"] > 0.0
    assert result["n_direct_scored"] == 12
    assert result["n_swapped_scored"] == 12


def test_mapping_audit_respects_frame_stride_and_visibility():
    direct = np.zeros((3, 12, 2), dtype=float)
    direct[:] = 20.0
    gt = direct.copy()
    visible = np.ones((3, 12), dtype=bool)
    visible[0, 0] = False
    gt[0, 0] = np.nan
    seq = SubJHMDBSequence(
        sequence_id="wave/clip_01",
        action="wave",
        frame_paths=tuple(Path(f"frame_{i:05d}.png") for i in range(1, 4)),
        frame_ids=np.asarray([1, 2, 3]),
        image_sizes=np.asarray([[100, 100]] * 3, dtype=np.int32),
        gt_xy=gt,
        gt_vis=visible,
        bbox_xyxy=np.asarray([[0.0, 0.0, 99.0, 99.0]] * 3),
    )
    result = compare_mapping_errors(seq, direct, np.ones((3, 12)), frame_stride=2)
    assert result["n_visible_labels_sampled"] == 23
    assert result["n_direct_scored"] == 23
    assert result["direct_mean_error_bbox_norm"] == 0.0
