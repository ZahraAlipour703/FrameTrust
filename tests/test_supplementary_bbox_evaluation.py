from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "supplementary_bbox_evaluation.py"
SPEC = importlib.util.spec_from_file_location("frametrust_supplementary_bbox_evaluation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_bbox_metrics_use_visible_in_frame_joints_and_bbox_diagonal():
    gt = np.asarray(
        [
            [[20.0, 20.0], [40.0, 20.0]],
            [[20.0, 20.0], [40.0, 20.0]],
        ]
    )
    pred = gt.copy()
    pred[0, 0, 0] += 5.0
    pred[1, 1, 0] += 10.0
    visible = np.ones((2, 2), dtype=bool)
    boxes = np.asarray([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 100.0]])
    sizes = np.asarray([[100.0, 100.0], [100.0, 100.0]])

    result = MODULE._bbox_sequence_metrics(pred, gt, visible, boxes, sizes)

    assert result["n_bbox_valid_frames"] == 2
    assert result["n_bbox_gt_points"] == 4
    assert result["n_bbox_detected_points"] == 4
    assert result["coverage_bbox"] == 1.0
    assert result["pck_bbox_diag_0.10"] == 1.0
    assert result["pck_bbox_diag_0.20"] == 1.0
    assert result["pck_bbox_diag_0.30"] == 1.0


def test_bbox_metrics_exclude_frame_without_valid_box_but_keep_other_frames():
    gt = np.asarray(
        [
            [[20.0, 20.0]],
            [[20.0, 20.0]],
        ]
    )
    pred = gt.copy()
    visible = np.ones((2, 1), dtype=bool)
    boxes = np.asarray([[0.0, 0.0, 100.0, 100.0], [np.nan, np.nan, np.nan, np.nan]])
    sizes = np.asarray([[100.0, 100.0], [100.0, 100.0]])

    result = MODULE._bbox_sequence_metrics(pred, gt, visible, boxes, sizes)

    assert result["n_bbox_valid_frames"] == 1
    assert result["n_bbox_gt_points"] == 1
    assert result["coverage_bbox"] == 1.0


def test_bbox_metrics_count_missing_predictions_as_incorrect_for_pck():
    gt = np.asarray([[[20.0, 20.0], [40.0, 20.0]]])
    pred = gt.copy()
    pred[0, 1] = np.nan
    visible = np.ones((1, 2), dtype=bool)
    boxes = np.asarray([[0.0, 0.0, 100.0, 100.0]])
    sizes = np.asarray([[100.0, 100.0]])

    result = MODULE._bbox_sequence_metrics(pred, gt, visible, boxes, sizes)

    assert result["n_bbox_gt_points"] == 2
    assert result["n_bbox_detected_points"] == 1
    assert result["coverage_bbox"] == 0.5
    assert result["pck_bbox_diag_0.20"] == 0.5


def test_saved_routing_choices_reconstruct_pose_from_frozen_candidates():
    names = ["raw", "linear_interpolation"]
    raw = np.zeros((2, 1, 2), dtype=float)
    interp = np.ones((2, 1, 2), dtype=float)
    prediction = {
        "candidate__raw": raw,
        "candidate__linear_interpolation": interp,
        "spatial_choices": np.asarray([[0], [1]], dtype=np.int64),
        "first_order_choices": np.asarray([[1], [1]], dtype=np.int64),
    }

    spatial = MODULE._pose_from_choices(prediction, names, "spatial_choices")
    first_order = MODULE._pose_from_choices(prediction, names, "first_order_choices")

    np.testing.assert_array_equal(spatial[:, 0], np.asarray([[0.0, 0.0], [1.0, 1.0]]))
    np.testing.assert_array_equal(first_order[:, 0], np.ones((2, 2)))
