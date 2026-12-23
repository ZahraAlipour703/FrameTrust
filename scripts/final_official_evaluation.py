#!/usr/bin/env python3
"""Three-stage, label-isolated final evaluation on the official Penn Action test split.

Commands:
  fit   - training-only 3-fold parameter selection and final refit on the 30 cached
          official-training development sequences.
  infer - run frozen models on every official test sequence without loading x/y,
          visibility, bbox, or action annotation arrays.
  score - load the official test annotations only after all prediction files exist,
          then score the frozen predictions once.

The development cache is reused; MediaPipe is not rerun on the 30 training sequences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from frametrust.selective import (  # noqa: E402
    DEFAULT_CANDIDATES,
    build_selective_features,
    candidate_error_targets,
    predict_candidate_errors,
    select_candidates,
)
from frametrust.sequence_routing import route_candidate_sequence  # noqa: E402
from evaluate_pattern_prior_second_order_routing import (  # noqa: E402
    ALL_METRIC_NAMES,
    SPATIAL_MARGIN,
    SPATIAL_METRIC_NAMES,
    _choose_parameters,
    _common_temporal_support,
    _evaluate_choices,
    _make_pattern_prior,
    _paired_ci,
    _sample_gt_valid_centers,
    _sequence_pattern_targets,
    second_order_route,
)
from evaluate_sequence_routing import (  # noqa: E402
    _action_balanced_folds,
    _load_cache_item,
)
from evaluate_selective_repair import _fit_selector_for_sequences  # noqa: E402
from evaluate_temporal_fidelity import (  # noqa: E402
    TEMPORAL_METRICS,
    temporal_ground_truth_mask,
    temporal_metric_values,
)
from evaluate_temporal_risk_predictability import _load_sequence_info  # noqa: E402
from penn_action_development import (  # noqa: E402
    CONDITIONS,
    MEDIAPIPE_JOINTS,
    PENN_JOINTS,
    as_scalar,
    confidence_aware_repair,
    decode_matlab_string,
    extract_predictions,
    ground_truth_masks_and_scales,
    interpolate_missing,
    interpolate_missing_only,
    one_euro_filter,
    savgol_filter_pose,
)

# These are the exact preprocessing defaults whose cache signature was verified
# against the user's existing 150 files.
PREPROCESSING = {
    "confidence_threshold": 0.35,
    "gap_every": 5,
    "fps": 30.0,
    "one_euro_min_cutoff": 1.0,
    "one_euro_beta": 0.007,
    "one_euro_derivative_cutoff": 1.0,
    "savgol_window": 5,
    "savgol_polyorder": 2,
}
DEFAULT_TEMPORAL_WEIGHTS = [0.0, 0.1, 0.5]
DEFAULT_SWITCH_PENALTIES = [0.0, 0.005]


def _json_safe(value: Any) -> Any:
    """Convert numpy values and non-finite floats to strict JSON-compatible data."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(path)


def _cache_configuration(
    dataset_root: Path,
    selected: list[str],
    conditions: list[str],
    names: list[str],
    mediapipe_version: str,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "mediapipe_version": mediapipe_version,
        "dataset_root": str(dataset_root.resolve()),
        "selected_sequences": selected,
        "conditions": conditions,
        "candidate_order": names,
        "penn_joint_indices_zero_based": PENN_JOINTS.tolist(),
        "mediapipe_joint_indices_zero_based": MEDIAPIPE_JOINTS.tolist(),
        **PREPROCESSING,
    }


def _sha256_json(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _model_fingerprint(
    arrays: dict[str, np.ndarray],
    identity: dict[str, Any],
) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(np.asarray(arrays[name]))
        digest.update(name.encode("utf-8"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    digest.update(json.dumps(
        _json_safe(identity), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8"))
    return digest.hexdigest()


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def _load_final_model(
    fit_dir: Path,
    condition: str,
    fit_metadata: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    model_path = fit_dir / f"final_model_{condition}.npz"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing frozen model file: {model_path}")
    with np.load(model_path, allow_pickle=False) as saved:
        arrays = {
            name: saved[name].copy()
            for name in (
                "mean", "std", "coefficients", "pattern_prior",
                "pattern_prior_support", "pattern_prior_scale",
            )
        }
    identity = fit_metadata["models"][condition]["fingerprint_identity"]
    fingerprint = _model_fingerprint(arrays, identity)
    expected = fit_metadata["models"][condition]["model_fingerprint"]
    if fingerprint != expected:
        raise ValueError(
            f"Frozen model fingerprint mismatch for {condition}; do not infer with altered files."
        )
    return arrays, fit_metadata["selected_parameters"][condition]


def _cache_signature(config: dict[str, Any]) -> str:
    # Match the original cache writer exactly: json.dumps default separators.
    encoded = json.dumps(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_cache_signature(
    source_metadata: dict[str, Any],
    dataset_root: Path,
    selected: list[str],
    conditions: list[str],
    names: list[str],
    mediapipe_version: str,
) -> tuple[str, dict[str, Any]]:
    expected = str(source_metadata["feature_cache"]["signature"])
    config = _cache_configuration(
        dataset_root, selected, conditions, names, mediapipe_version
    )
    observed = _cache_signature(config)
    if observed != expected:
        raise ValueError(
            "The reconstructed preprocessing configuration does not match the "
            "existing feature-cache signature. Stop; do not regenerate or reuse "
            "these caches with guessed settings. "
            f"Expected {expected}, reconstructed {observed}."
        )
    return observed, config


def fit_final_models(args: argparse.Namespace) -> int:
    started = time.time()
    source_out = args.source_out.resolve()
    dataset_root = args.dataset_root.resolve()
    fit_dir = args.fit_dir.resolve()
    metadata_path = source_out / "run_metadata.json"
    cache_dir = source_out / "feature_cache"
    if not metadata_path.is_file() or not cache_dir.is_dir():
        raise FileNotFoundError(
            f"Expected run_metadata.json and feature_cache/ under {source_out}"
        )
    final_metadata_path = fit_dir / "final_fit_metadata.json"
    if final_metadata_path.exists():
        raise FileExistsError(
            f"A frozen fit already exists at {fit_dir}. Use a new --fit-dir for a new protocol."
        )

    source_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not np.isclose(args.fps, PREPROCESSING["fps"], rtol=0.0, atol=1e-12):
        raise ValueError(
            "The cached feature pipeline is fixed at 30 FPS; final fitting must use --fps 30."
        )
    selected = [str(x).zfill(4) for x in source_metadata["selected_sequences"]]
    conditions = list(source_metadata["conditions"])
    names = list(source_metadata["candidate_order"])
    if len(selected) != 30 or len(set(selected)) != 30:
        raise ValueError(
            f"Expected the verified 30-sequence development cohort; received {len(selected)} IDs."
        )
    if conditions != CONDITIONS:
        raise ValueError(
            f"Expected all five conditions in this order: {CONDITIONS}; found {conditions}"
        )
    if names != list(DEFAULT_CANDIDATES):
        raise ValueError(
            f"Candidate order differs from the verified cache contract: {names}"
        )

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("MediaPipe is required in the active Python environment") from exc

    signature, cache_config = _validate_cache_signature(
        source_metadata, dataset_root, selected, conditions, names, mp.__version__
    )
    ridge = float(
        args.spatial_ridge
        if args.spatial_ridge is not None
        else source_metadata.get("ridge", 10.0)
    )
    if ridge < 0:
        raise ValueError("Spatial Ridge penalty must be non-negative.")

    fit_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Cache signature verified: {signature}\n"
        f"Training-only fit: {len(selected)} sequences, {len(conditions)} conditions, "
        f"{args.inner_folds}-fold action-balanced CV.",
        flush=True,
    )

    # Read training annotations only. This helper independently enforces train=1.
    infos: dict[str, dict[str, Any]] = {}
    for seq in selected:
        clean_cache_path = cache_dir / f"{seq}_{conditions[0]}.npz"
        clean_item = _load_cache_item(clean_cache_path, names, signature)
        infos[seq] = _load_sequence_info(
            dataset_root, seq, clean_item["gt_xy"]
        )
        if not np.allclose(
            infos[seq]["gt_xy"], clean_item["gt_xy"], equal_nan=True
        ):
            raise ValueError(f"Training GT/cache mismatch for sequence {seq}")
        del clean_item

    temporal_weights = sorted(set(float(x) for x in args.temporal_weights.split(",") if x.strip()))
    switch_penalties = sorted(set(float(x) for x in args.switch_penalties.split(",") if x.strip()))
    if not temporal_weights or not switch_penalties:
        raise ValueError("Temporal-weight and switch-penalty grids must be non-empty.")
    if any(not np.isfinite(x) or x < 0 for x in temporal_weights + switch_penalties):
        raise ValueError("All temporal weights and switch penalties must be finite and non-negative.")
    if 0.0 not in temporal_weights:
        temporal_weights.insert(0, 0.0)
    if not any(x > 0 for x in temporal_weights):
        raise ValueError("The grid must include at least one positive temporal weight.")

    guardrails = {
        "pck_tolerance": args.pck_tolerance,
        "minimum_coverage": args.minimum_coverage,
        "maximum_false_correction_increase": args.maximum_false_correction_increase,
        "maximum_temporal_support_drop": args.maximum_temporal_support_drop,
        "maximum_sequence_pck_drop": args.maximum_sequence_pck_drop,
        "maximum_sequence_false_correction_increase": args.maximum_sequence_false_correction_increase,
        "maximum_single_sequence_false_correction_increase": args.maximum_single_sequence_false_correction_increase,
        "minimum_sequence_guardrail_support": args.minimum_sequence_guardrail_support,
    }

    selection_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    model_metadata: dict[str, Any] = {}
    selected_parameter_metadata: dict[str, Any] = {}

    for condition_idx, condition in enumerate(conditions):
        print(f"\n[{condition}] loading the 30 verified training cache items", flush=True)
        cache: dict[tuple[str, str], dict[str, Any]] = {}
        pattern_targets: dict[str, np.ndarray] = {}
        center_counts: dict[str, int] = {}

        for seq_idx, seq in enumerate(selected):
            item = _load_cache_item(
                cache_dir / f"{seq}_{condition}.npz", names, signature
            )
            if not np.allclose(
                item["gt_xy"], infos[seq]["gt_xy"], equal_nan=True
            ):
                raise ValueError(f"Training GT/cache mismatch for {seq}/{condition}")
            cache[(seq, condition)] = item
            centers = _sample_gt_valid_centers(
                infos[seq]["valid_gt"],
                args.max_pattern_centers_per_sequence,
                args.seed + condition_idx * 100003 + seq_idx * 1009,
            )
            center_counts[seq] = int(len(centers))
            pattern_targets[seq] = _sequence_pattern_targets(
                item, infos[seq], names, centers, args.fps
            )

        folds = _action_balanced_folds(
            cache,
            condition,
            selected,
            args.inner_folds,
            args.seed + condition_idx * 9176,
        )
        validation_ids = [seq for fold in folds for seq in fold]
        if sorted(validation_ids) != sorted(selected) or len(validation_ids) != len(set(validation_ids)):
            raise RuntimeError(
                f"{condition}: CV folds must validate every training sequence exactly once."
            )
        for fold_idx, fold in enumerate(folds):
            for seq in fold:
                fold_rows.append({
                    "condition": condition,
                    "fold": fold_idx,
                    "sequence": seq,
                    "action": cache[(seq, condition)]["action"],
                    "role": "validation",
                })

        inner_config_rows: list[dict[str, Any]] = []
        inner_spatial_rows: list[dict[str, Any]] = []
        for fold_idx, validation_sequences in enumerate(folds):
            validation_set = set(validation_sequences)
            training_sequences = [
                seq for seq in selected if seq not in validation_set
            ]
            if len(training_sequences) < 3:
                raise RuntimeError("Too few training sequences remain in a CV fold.")

            spatial_model = _fit_selector_for_sequences(
                cache,
                condition,
                training_sequences,
                ridge,
                f"final-fit CV fold {fold_idx + 1}/{len(folds)} condition={condition}",
            )
            fold_prior, _, _ = _make_pattern_prior(training_sequences, pattern_targets)

            for val_seq in validation_sequences:
                item = cache[(val_seq, condition)]
                predicted = predict_candidate_errors(spatial_model, item["features"])
                baseline_choices = select_candidates(predicted, SPATIAL_MARGIN)
                baseline_metrics, _ = _evaluate_choices(
                    item, baseline_choices, names, infos[val_seq], args.fps
                )
                inner_spatial_rows.append({
                    "sequence": val_seq,
                    **baseline_metrics,
                })

                for lam in temporal_weights:
                    for rho in switch_penalties:
                        if lam == 0.0:
                            choices = route_candidate_sequence(
                                predicted,
                                item["candidates"],
                                names,
                                min_predicted_gain=SPATIAL_MARGIN,
                                switch_penalty=rho,
                                mode="constant",
                            )
                        else:
                            choices = second_order_route(
                                predicted,
                                item["candidates"],
                                names,
                                fold_prior,
                                temporal_weight=lam,
                                switch_penalty=rho,
                                min_predicted_gain=SPATIAL_MARGIN,
                            )
                        metrics, _ = _evaluate_choices(
                            item, choices, names, infos[val_seq], args.fps
                        )
                        inner_config_rows.append({
                            "sequence": val_seq,
                            "fold": fold_idx,
                            "temporal_weight": lam,
                            "switch_penalty": rho,
                            **metrics,
                        })

        if len(inner_spatial_rows) != len(selected):
            raise RuntimeError(
                f"{condition}: expected {len(selected)} validation rows, "
                f"found {len(inner_spatial_rows)}."
            )

        first_weight, first_rho, first_sweep, first_decision = _choose_parameters(
            inner_config_rows,
            inner_spatial_rows,
            [0.0],
            args.pck_tolerance,
            args.minimum_coverage,
            args.maximum_false_correction_increase,
            args.maximum_temporal_support_drop,
            args.maximum_sequence_pck_drop,
            args.maximum_sequence_false_correction_increase,
            args.maximum_single_sequence_false_correction_increase,
            args.minimum_sequence_guardrail_support,
        )
        if not np.isfinite(first_weight) or not np.isfinite(first_rho):
            first_weight, first_rho = 0.0, 0.0
            first_decision["fallback"] = "spatial_only_no_feasible_first_order_setting"

        positive_weights = [x for x in temporal_weights if x > 0.0]
        second_weight, second_rho, second_sweep, second_decision = _choose_parameters(
            inner_config_rows,
            inner_spatial_rows,
            positive_weights,
            args.pck_tolerance,
            args.minimum_coverage,
            args.maximum_false_correction_increase,
            args.maximum_temporal_support_drop,
            args.maximum_sequence_pck_drop,
            args.maximum_sequence_false_correction_increase,
            args.maximum_single_sequence_false_correction_increase,
            args.minimum_sequence_guardrail_support,
        )
        if not np.isfinite(second_weight) or not np.isfinite(second_rho):
            second_weight, second_rho = 0.0, first_rho
            second_decision["fallback"] = (
                "first_order_setting_no_feasible_positive_temporal_weight"
            )
            second_decision["fallback_temporal_weight"] = 0.0
            second_decision["fallback_switch_penalty"] = first_rho

        for kind, sweep in (("first_order", first_sweep), ("second_order", second_sweep)):
            if not sweep.empty:
                for row in sweep.to_dict(orient="records"):
                    sweep_rows.append({
                        "condition": condition,
                        "selection_kind": kind,
                        **row,
                    })

        # Refit the spatial model and temporal prior on all 30 official-train sequences.
        final_spatial_model = _fit_selector_for_sequences(
            cache, condition, selected, ridge,
            f"final refit on all {len(selected)} selected training sequences/{condition}",
        )
        final_prior, prior_scale, prior_support = _make_pattern_prior(
            selected, pattern_targets
        )

        selected_parameters = {
            "spatial_margin": float(SPATIAL_MARGIN),
            "first_order": {
                "temporal_weight": float(first_weight),
                "switch_penalty": float(first_rho),
                "selection": _json_safe(first_decision),
            },
            "pattern_second_order": {
                "temporal_weight": float(second_weight),
                "switch_penalty": float(second_rho),
                "selection": _json_safe(second_decision),
            },
        }
        model_arrays = {
            "mean": np.asarray(final_spatial_model["mean"], dtype=np.float64),
            "std": np.asarray(final_spatial_model["std"], dtype=np.float64),
            "coefficients": np.asarray(final_spatial_model["coefficients"], dtype=np.float64),
            "pattern_prior": np.asarray(final_prior, dtype=np.float64),
            "pattern_prior_support": np.asarray(prior_support, dtype=np.float64),
            "pattern_prior_scale": np.asarray(prior_scale, dtype=np.float64),
        }
        fingerprint_identity = {
            "condition": condition,
            "source_cache_signature": signature,
            "training_sequences": selected,
            "candidate_order": names,
            "selected_parameters": selected_parameters,
            "spatial_ridge": ridge,
            "fixed_spatial_margin": SPATIAL_MARGIN,
            "fps": args.fps,
        }
        model_fingerprint = _model_fingerprint(model_arrays, fingerprint_identity)
        _atomic_savez(
            fit_dir / f"final_model_{condition}.npz",
            **model_arrays,
        )

        selected_parameter_metadata[condition] = selected_parameters
        model_metadata[condition] = {
            "model_fingerprint": model_fingerprint,
            "fingerprint_identity": fingerprint_identity,
            "spatial_training_samples": int(final_spatial_model["training_samples"]),
            "spatial_feature_count": int(final_spatial_model["n_features"]),
            "candidate_count": int(final_spatial_model["n_candidates"]),
            "pattern_prior_q95_scale": float(prior_scale),
            "pattern_prior_mean_support": float(np.mean(prior_support)),
            "pattern_centers_per_sequence": center_counts,
            "training_sequences": selected,
            "model_file": f"final_model_{condition}.npz",
        }
        selection_rows.append({
            "condition": condition,
            "n_training_sequences": len(selected),
            "n_cv_validation_sequences": len(inner_spatial_rows),
            "first_order_lambda": first_weight,
            "first_order_switch_penalty": first_rho,
            "first_order_fallback": first_decision.get("fallback", "none"),
            "second_order_lambda": second_weight,
            "second_order_switch_penalty": second_rho,
            "second_order_fallback": second_decision.get("fallback", "none"),
            "n_feasible_first_order_pairs": first_decision.get("n_feasible_parameter_pairs", 0),
            "n_feasible_second_order_pairs": second_decision.get("n_feasible_parameter_pairs", 0),
            "pattern_prior_q95_scale": prior_scale,
            "pattern_prior_mean_support": float(np.mean(prior_support)),
        })
        print(
            f"[{condition}] selected first-order rho={first_rho:g}; "
            f"pattern lambda={second_weight:g}, rho={second_rho:g}; "
            f"second-order status={second_decision.get('fallback', 'selected')}",
            flush=True,
        )
        del cache, pattern_targets

    selection_df = pd.DataFrame(selection_rows)
    selection_df.to_csv(fit_dir / "final_parameter_selection.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(
        fit_dir / "final_training_cv_parameter_sweep.csv", index=False
    )
    pd.DataFrame(fold_rows).to_csv(
        fit_dir / "final_training_cv_folds.csv", index=False
    )

    fit_fingerprint = _sha256_json({
        "source_cache_signature": signature,
        "training_sequences": selected,
        "conditions": conditions,
        "models": {
            condition: model_metadata[condition]["model_fingerprint"]
            for condition in conditions
        },
    })
    fit_metadata = {
        "protocol": "final_training_fit_for_official_test_evaluation",
        "protocol_version": 1,
        "source_output": str(source_out),
        "dataset_root": str(dataset_root),
        "source_cache_signature": signature,
        "cache_signature_reconstructed_and_verified": True,
        "verified_preprocessing_configuration": cache_config,
        "mediapipe_version": mp.__version__,
        "training_split": "official Penn Action train only; validated by load_sequence(train=1)",
        "training_sequences": selected,
        "conditions": conditions,
        "candidate_order": names,
        "spatial_ridge": ridge,
        "fps_assumed": args.fps,
        "fixed_spatial_margin": SPATIAL_MARGIN,
        "cross_validation": {
            "protocol": "one 3-fold action-balanced partition over the 30 selected official-training sequences; each sequence is validation exactly once",
            "inner_folds": len(folds),
            "all_training_sequences_validated_once": True,
            "fold_assignments_file": "final_training_cv_folds.csv",
            "selection_grid": {
                "temporal_weights": temporal_weights,
                "switch_penalties": switch_penalties,
            },
            "selection_guardrails": guardrails,
            "all_fold_validation_metrics_are_for_parameter_selection_only": True,
        },
        "refit": "spatial error predictor and temporal pattern prior refitted on all 30 selected official-training sequences after CV parameter selection",
        "selected_parameters": selected_parameter_metadata,
        "models": model_metadata,
        "fit_fingerprint": fit_fingerprint,
        "official_test_split_read": False,
        "limitations": [
            "The 30-sequence cohort is a selected development subset of the official training split, not the full official training set.",
            "Cross-validation metrics are used for hyperparameter selection, not presented as an independent performance estimate.",
            "The pattern prior is a condition-specific, sequence-balanced global prior over candidate identity triplets.",
            "Temporal annotations are the evaluation target and are not biomechanical ground truth.",
            "The routed sequence objective is offline/non-causal and uses centered three-frame costs.",
        ],
        "runtime_seconds": round(time.time() - started, 2),
    }
    _write_json(final_metadata_path, fit_metadata)
    print(f"\nFrozen training fit saved to: {fit_dir}")
    print(f"Fit fingerprint: {fit_fingerprint}")
    print("Official test annotations were not read during fitting.")
    return 0


def _scan_official_split(dataset_root: Path) -> tuple[list[str], dict[str, int], list[str]]:
    """Read only the official train flag; obtain frame counts from image files.

    Do not load x/y/visibility/bbox/action or nframes from test MAT files during
    inference. Frame counts are taken from the JPEG directories, which are the
    actual inputs to the detector and are independently checked against nframes
    later, in the separate scoring stage.
    """
    labels_dir = dataset_root / "labels"
    frames_root = dataset_root / "frames"
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Penn Action labels directory not found: {labels_dir}")
    if not frames_root.is_dir():
        raise FileNotFoundError(f"Penn Action frames directory not found: {frames_root}")
    train_ids: list[str] = []
    test_ids: list[str] = []
    frame_counts: dict[str, int] = {}
    for label_path in sorted(labels_dir.glob("*.mat")):
        sequence = label_path.stem.zfill(4)
        metadata = loadmat(
            str(label_path),
            variable_names=["train"],
            squeeze_me=True,
        )
        if "train" not in metadata:
            raise ValueError(
                f"{label_path.name} lacks the official train split flag."
            )
        train_value = np.asarray(metadata["train"])
        if train_value.size != 1 or train_value.dtype.kind not in "biuf":
            raise ValueError(
                f"Cannot interpret official train flag in {label_path.name}: "
                f"shape={train_value.shape}, dtype={train_value.dtype}, value={train_value!r}"
            )
        train_number = float(train_value.reshape(-1)[0])
        # Penn Action uses +1 for official training sequences and -1 for test sequences.
        # Reference loaders implement this convention as bool(train + 1).
        if not np.isfinite(train_number) or train_number not in (-1.0, 1.0):
            raise ValueError(
                f"Invalid official train flag in {label_path.name}: {train_number!r}; "
                "expected +1=train or -1=test."
            )
        frame_dir = frames_root / sequence
        if not frame_dir.is_dir():
            raise FileNotFoundError(f"Missing frame directory for sequence {sequence}: {frame_dir}")
        frames = sorted(frame_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        if not frames:
            raise ValueError(f"No JPG frames found for sequence {sequence}.")
        if any(not path.stem.isdigit() for path in frames):
            raise ValueError(f"Non-numeric frame filename in sequence {sequence}.")
        frame_counts[sequence] = len(frames)
        (train_ids if int(train_number) == 1 else test_ids).append(sequence)
    if not test_ids:
        raise RuntimeError("No official test sequences were discovered.")
    if set(train_ids) & set(test_ids):
        raise RuntimeError("Official train/test split overlap detected.")
    return sorted(train_ids), frame_counts, sorted(test_ids)


def _load_prediction_file(
    path: Path,
    sequence: str,
    condition: str,
    fingerprint: str,
    names: list[str],
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["sequence"].item()) != sequence:
            raise ValueError(f"Wrong sequence identifier in {path}")
        if str(saved["condition"].item()) != condition:
            raise ValueError(f"Wrong condition in {path}")
        if str(saved["model_fingerprint"].item()) != fingerprint:
            raise ValueError(f"Stale or altered model prediction file: {path}")
        required = [
            "sizes", "predicted_errors", "spatial_choices",
            "first_order_choices", "first_order_matched_rho_choices",
            "pattern_second_order_choices",
        ] + [f"candidate__{name}" for name in names]
        missing = [key for key in required if key not in saved]
        if missing:
            raise ValueError(f"Prediction file {path} lacks keys: {missing}")
        result = {key: saved[key].copy() for key in required}
    raw = result[f"candidate__{names[0]}"]
    expected_pose_shape = raw.shape
    if raw.ndim != 3 or raw.shape[-1] != 2:
        raise ValueError(f"Malformed candidate pose in {path}")
    expected_choice_shape = raw.shape[:2]
    if result["sizes"].shape != (raw.shape[0], 2):
        raise ValueError(f"Malformed frame-size array in {path}")
    if result["predicted_errors"].shape != (*expected_choice_shape, len(names)):
        raise ValueError(f"Malformed predicted-error array in {path}")
    for key in (
        "spatial_choices", "first_order_choices",
        "first_order_matched_rho_choices", "pattern_second_order_choices",
    ):
        if result[key].shape != expected_choice_shape:
            raise ValueError(f"Malformed {key} in {path}")
    for name in names:
        if result[f"candidate__{name}"].shape != expected_pose_shape:
            raise ValueError(f"Candidate array shape mismatch in {path}: {name}")
    return result


def infer_official_test(args: argparse.Namespace) -> int:
    started = time.time()
    fit_dir = args.fit_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    fit_meta_path = fit_dir / "final_fit_metadata.json"
    if not fit_meta_path.is_file():
        raise FileNotFoundError(f"Run the fit command first: {fit_meta_path}")
    fit_metadata = json.loads(fit_meta_path.read_text(encoding="utf-8"))
    if fit_metadata.get("official_test_split_read") is not False:
        raise ValueError("Fit metadata does not certify a training-only fit.")
    if str(dataset_root) != fit_metadata["dataset_root"]:
        raise ValueError(
            "Inference dataset_root differs from the root used to verify the source cache."
        )

    try:
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("MediaPipe is required in the active Python environment") from exc
    if mp.__version__ != fit_metadata["mediapipe_version"]:
        raise RuntimeError(
            f"MediaPipe version mismatch: fit={fit_metadata['mediapipe_version']}, "
            f"inference={mp.__version__}. Recreate the frozen fit only after resolving this."
        )

    names = list(fit_metadata["candidate_order"])
    conditions = list(fit_metadata["conditions"])
    train_ids, frame_counts, test_ids = _scan_official_split(dataset_root)
    missing_train = sorted(set(fit_metadata["training_sequences"]) - set(train_ids))
    if missing_train:
        raise ValueError(f"Fit sequences are not official train members: {missing_train}")
    overlap = sorted(set(test_ids) & set(fit_metadata["training_sequences"]))
    if overlap:
        raise ValueError(f"Training/test overlap detected: {overlap}")

    prediction_dir = fit_dir / "official_test_predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = fit_dir / "official_test_inference_metadata.json"
    fit_fingerprint = fit_metadata["fit_fingerprint"]
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing_manifest.get("fit_fingerprint") != fit_fingerprint
            or existing_manifest.get("test_sequences") != test_ids
            or existing_manifest.get("conditions") != conditions
        ):
            raise ValueError("Existing test inference manifest belongs to a different fit or test split.")

    manifest = {
        "protocol": "frozen_official_test_inference_without_annotation_arrays",
        "fit_fingerprint": fit_fingerprint,
        "test_sequences": test_ids,
        "n_test_sequences": len(test_ids),
        "test_frame_counts_from_frame_directories": frame_counts,
        "conditions": conditions,
        "candidate_order": names,
        "selected_router_by_condition": {
            condition: {
                "route": (
                    "positive_weight_pattern_prior_second_order"
                    if float(fit_metadata["selected_parameters"][condition]["pattern_second_order"]["temporal_weight"]) > 0.0
                    else "first_order_fallback_no_feasible_positive_pattern_weight"
                ),
                "temporal_weight": float(
                    fit_metadata["selected_parameters"][condition]["pattern_second_order"]["temporal_weight"]
                ),
                "switch_penalty": float(
                    fit_metadata["selected_parameters"][condition]["pattern_second_order"]["switch_penalty"]
                ),
                "fallback": fit_metadata["selected_parameters"][condition]["pattern_second_order"].get("selection", {}).get("fallback"),
            }
            for condition in conditions
        },
        "annotation_variables_loaded_during_inference": ["train"],
        "annotation_variables_not_loaded_during_inference": [
            "x", "y", "visibility", "bbox", "action"
        ],
        "test_ground_truth_opened": False,
        "predictions_directory": str(prediction_dir),
        "complete": False,
    }
    _write_json(manifest_path, manifest)

    model_data: dict[str, tuple[dict[str, np.ndarray], dict[str, Any], str]] = {}
    for condition in conditions:
        arrays, params = _load_final_model(fit_dir, condition, fit_metadata)
        fingerprint = fit_metadata["models"][condition]["model_fingerprint"]
        model_data[condition] = (arrays, params, fingerprint)

    processed = 0
    skipped = 0
    for seq_idx, sequence in enumerate(test_ids, start=1):
        frame_dir = dataset_root / "frames" / sequence
        if not frame_dir.is_dir():
            raise FileNotFoundError(f"Missing frame directory for test sequence {sequence}")
        frames = sorted(frame_dir.glob("*.jpg"), key=lambda p: int(p.stem))
        expected_frames = frame_counts[sequence]
        if len(frames) != expected_frames:
            raise ValueError(
                f"Test sequence {sequence}: found {len(frames)} frames, "
                f"split metadata says {expected_frames}."
            )
        print(
            f"\n[{seq_idx}/{len(test_ids)}] test sequence {sequence}: {expected_frames} frames",
            flush=True,
        )

        for condition in conditions:
            model_arrays, params, model_fp = model_data[condition]
            pred_path = prediction_dir / f"{sequence}_{condition}.npz"
            if pred_path.is_file():
                try:
                    _load_prediction_file(pred_path, sequence, condition, model_fp, names)
                    skipped += 1
                    print(f"  {condition}: frozen prediction exists; skipped", flush=True)
                    continue
                except Exception:
                    print(f"  {condition}: existing prediction failed validation; regenerating", flush=True)

            raw, confidence, sizes = extract_predictions(
                frames,
                condition,
                mp.solutions.pose,
                int(PREPROCESSING["gap_every"]),
                sequence,
            )
            if raw.shape[0] != expected_frames or not np.isfinite(sizes).all() or (sizes <= 0).any():
                raise ValueError(f"Invalid prediction/frame-size arrays for {sequence}/{condition}.")

            candidates = {
                "raw": raw,
                "linear_interpolation": interpolate_missing(
                    raw, confidence, PREPROCESSING["confidence_threshold"]
                ),
                "linear_missing_only": interpolate_missing_only(
                    raw, confidence, PREPROCESSING["confidence_threshold"]
                ),
                "confidence_aware": confidence_aware_repair(
                    raw, confidence, PREPROCESSING["confidence_threshold"]
                ),
                "one_euro": one_euro_filter(
                    raw, confidence, sizes,
                    PREPROCESSING["confidence_threshold"],
                    PREPROCESSING["fps"],
                    PREPROCESSING["one_euro_min_cutoff"],
                    PREPROCESSING["one_euro_beta"],
                    PREPROCESSING["one_euro_derivative_cutoff"],
                ),
                "savgol": savgol_filter_pose(
                    raw, confidence, sizes,
                    PREPROCESSING["confidence_threshold"],
                    PREPROCESSING["savgol_window"],
                    PREPROCESSING["savgol_polyorder"],
                ),
            }
            features = build_selective_features(
                raw, confidence, sizes, candidates,
                PREPROCESSING["confidence_threshold"],
            )
            predicted = predict_candidate_errors(
                {
                    "mean": model_arrays["mean"],
                    "std": model_arrays["std"],
                    "coefficients": model_arrays["coefficients"],
                },
                features,
            )
            margin = float(params["spatial_margin"])
            spatial_choices = select_candidates(predicted, margin)
            first_params = params["first_order"]
            first_choices = route_candidate_sequence(
                predicted,
                candidates,
                names,
                min_predicted_gain=margin,
                switch_penalty=float(first_params["switch_penalty"]),
                mode="constant",
            )
            second_params = params["pattern_second_order"]
            matched_rho_choices = route_candidate_sequence(
                predicted,
                candidates,
                names,
                min_predicted_gain=margin,
                switch_penalty=float(second_params["switch_penalty"]),
                mode="constant",
            )
            second_choices = second_order_route(
                predicted,
                candidates,
                names,
                model_arrays["pattern_prior"],
                temporal_weight=float(second_params["temporal_weight"]),
                switch_penalty=float(second_params["switch_penalty"]),
                min_predicted_gain=margin,
            )

            payload: dict[str, Any] = {
                "sequence": np.asarray(sequence),
                "condition": np.asarray(condition),
                "model_fingerprint": np.asarray(model_fp),
                "n_frames": np.asarray(expected_frames, dtype=np.int32),
                "sizes": sizes.astype(np.int32),
                "predicted_errors": predicted.astype(np.float32),
                "spatial_choices": spatial_choices.astype(np.int16),
                "first_order_choices": first_choices.astype(np.int16),
                "first_order_matched_rho_choices": matched_rho_choices.astype(np.int16),
                "pattern_second_order_choices": second_choices.astype(np.int16),
            }
            for name in names:
                payload[f"candidate__{name}"] = candidates[name].astype(np.float64)
            _atomic_savez(pred_path, **payload)
            processed += 1
            print(
                f"  {condition}: predictions frozen ({len(frames)} frames)",
                flush=True,
            )

    expected_files = len(test_ids) * len(conditions)
    actual_files = 0
    for sequence in test_ids:
        for condition in conditions:
            prediction_path = prediction_dir / f"{sequence}_{condition}.npz"
            if not prediction_path.is_file():
                raise RuntimeError(f"Missing frozen predictions: {prediction_path}")
            _load_prediction_file(
                prediction_path,
                sequence,
                condition,
                model_data[condition][2],
                names,
            )
            actual_files += 1
    if actual_files != expected_files:
        raise RuntimeError(f"Expected {expected_files} prediction files, validated {actual_files}.")

    manifest.update({
        "complete": True,
        "prediction_files_expected": expected_files,
        "prediction_files_validated": actual_files,
        "new_prediction_files_created_this_run": processed,
        "existing_prediction_files_reused": skipped,
        "runtime_seconds": round(time.time() - started, 2),
        "test_ground_truth_opened": False,
    })
    _write_json(manifest_path, manifest)
    print(
        f"\nFrozen test inference complete: {actual_files} files across "
        f"{len(test_ids)} test sequences and {len(conditions)} conditions.",
        flush=True,
    )
    print("No test x/y/visibility/bbox/action annotations were loaded.")
    return 0


def _normalize_frame_major_annotation(
    value: Any,
    *,
    nframes: int,
    columns: int,
    field: str,
    sequence: str,
) -> np.ndarray:
    """Normalize a Penn Action annotation matrix to (frames, columns).

    Released/derived MATLAB files may expose the same annotation matrix in
    frame-major or column-major orientation. Accept both layouts explicitly.
    """
    array = np.asarray(value).squeeze()
    if array.ndim != 2:
        raise ValueError(
            f"Invalid {field} annotation rank in test sequence {sequence}: "
            f"expected 2-D, found shape {array.shape}."
        )
    if array.shape == (nframes, columns):
        return array
    if array.shape == (columns, nframes):
        return array.T
    raise ValueError(
        f"Unexpected {field} annotation shape in test sequence {sequence}: "
        f"found {array.shape}; expected {(nframes, columns)} or "
        f"{(columns, nframes)}."
    )


def _normalize_test_bbox_annotation(
    value: Any,
    *,
    nframes: int,
    sequence: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize complete boxes; isolate incomplete boxes from bbox metrics.

    The primary torso-normalized evaluation does not use bounding boxes.
    If exactly one frame's box is absent and its temporal position cannot be
    established from the MAT file, do not guess an alignment: mark bbox
    metrics unavailable for that sequence while retaining all joint-based
    primary and temporal metrics.
    """
    raw = np.asarray(value, dtype=float).squeeze()
    if raw.ndim == 2 and raw.shape == (nframes, 4):
        return raw, {
            "status": "complete",
            "observed_shape": list(raw.shape),
        }
    if raw.ndim == 2 and raw.shape == (4, nframes):
        normalized = raw.T
        return normalized, {
            "status": "complete_transposed",
            "observed_shape": list(raw.shape),
        }
    one_short_shapes = {(nframes - 1, 4), (4, nframes - 1)}
    if raw.ndim == 2 and raw.shape in one_short_shapes:
        return np.full((nframes, 4), np.nan, dtype=float), {
            "status": "incomplete_one_frame_box_missing_excluded",
            "observed_shape": list(raw.shape),
            "expected_shapes": [[nframes, 4], [4, nframes]],
            "bbox_metrics_available": False,
        }
    raise ValueError(
        f"Unexpected bbox annotation shape in test sequence {sequence}: "
        f"found {raw.shape}; expected {(nframes, 4)} or {(4, nframes)}, "
        f"or a one-row-short annotation."
    )


def _load_test_ground_truth(
    dataset_root: Path,
    sequence: str,
    expected_frames: int,
) -> dict[str, Any]:
    """Load test annotations only in the dedicated scoring command."""
    label_path = dataset_root / "labels" / f"{sequence}.mat"
    labels = loadmat(str(label_path))
    required = {"train", "nframes", "x", "y", "visibility", "bbox", "action"}
    missing = required - set(labels)
    if missing:
        raise ValueError(f"{label_path.name} lacks annotation fields: {sorted(missing)}")
    train_flag = int(as_scalar(labels["train"]))
    nframes = int(as_scalar(labels["nframes"]))
    if train_flag != -1:
        raise ValueError(
            f"Scoring expected official test sequence {sequence} with train=-1; found {train_flag}."
        )
    if nframes != expected_frames:
        raise ValueError(
            f"Test annotation frame count changed for {sequence}: {nframes} != {expected_frames}."
        )
    x = _normalize_frame_major_annotation(
        labels["x"], nframes=nframes, columns=13, field="x", sequence=sequence
    ).astype(float)
    y = _normalize_frame_major_annotation(
        labels["y"], nframes=nframes, columns=13, field="y", sequence=sequence
    ).astype(float)
    visible = _normalize_frame_major_annotation(
        labels["visibility"],
        nframes=nframes,
        columns=13,
        field="visibility",
        sequence=sequence,
    ).astype(bool)
    bbox, bbox_annotation_info = _normalize_test_bbox_annotation(
        labels["bbox"], nframes=nframes, sequence=sequence
    )
    return {
        "gt_xy": np.stack([x[:, PENN_JOINTS], y[:, PENN_JOINTS]], axis=-1),
        "gt_vis": visible[:, PENN_JOINTS],
        "bbox_xyxy": bbox,
        "bbox_annotation_info": bbox_annotation_info,
        "action": decode_matlab_string(labels["action"]),
    }


def score_official_test(args: argparse.Namespace) -> int:
    started = time.time()
    fit_dir = args.fit_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    fit_meta_path = fit_dir / "final_fit_metadata.json"
    inference_meta_path = fit_dir / "official_test_inference_metadata.json"
    if not fit_meta_path.is_file() or not inference_meta_path.is_file():
        raise FileNotFoundError("Run fit and infer before scoring official test annotations.")
    score_meta_path = fit_dir / "official_test_scoring_metadata.json"
    if score_meta_path.exists():
        raise FileExistsError(
            "Official test scoring output already exists. Treat the test result as frozen; "
            "do not repeatedly inspect it for tuning."
        )

    fit_metadata = json.loads(fit_meta_path.read_text(encoding="utf-8"))
    if not np.isclose(args.fps, float(fit_metadata["fps_assumed"]), rtol=0.0, atol=1e-12):
        raise ValueError(
            f"Scoring FPS ({args.fps}) must match frozen fit FPS ({fit_metadata['fps_assumed']})."
        )
    inference_metadata = json.loads(inference_meta_path.read_text(encoding="utf-8"))
    if inference_metadata.get("fit_fingerprint") != fit_metadata.get("fit_fingerprint"):
        raise ValueError("Test inference predictions were generated from a different frozen fit.")
    if not inference_metadata.get("complete", False):
        raise RuntimeError("Test inference is incomplete; no test annotations will be opened.")
    if inference_metadata.get("test_ground_truth_opened") is not False:
        raise ValueError("Inference metadata does not certify label-isolated inference.")
    if str(dataset_root) != fit_metadata["dataset_root"]:
        raise ValueError("Scoring dataset_root differs from the fitted dataset root.")

    names = list(fit_metadata["candidate_order"])
    conditions = list(fit_metadata["conditions"])
    test_ids = list(inference_metadata["test_sequences"])
    frame_counts = {
        str(k): int(v)
        for k, v in inference_metadata["test_frame_counts_from_frame_directories"].items()
    }
    prediction_dir = fit_dir / "official_test_predictions"
    sequence_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    bbox_annotation_issues: list[dict[str, Any]] = []

    print(
        f"Scoring frozen predictions for {len(test_ids)} official test sequences. "
        "This is the first stage that loads test annotation arrays.",
        flush=True,
    )
    for seq_idx, sequence in enumerate(test_ids, start=1):
        print(f"[{seq_idx}/{len(test_ids)}] scoring {sequence}", flush=True)
        gt_data = _load_test_ground_truth(
            dataset_root, sequence, frame_counts[sequence]
        )
        bbox_info = gt_data["bbox_annotation_info"]
        if not bbox_info["status"].startswith("complete"):
            issue = {"sequence": sequence, **bbox_info}
            bbox_annotation_issues.append(issue)
            print(
                f"[warning] {sequence}: incomplete bbox annotation "
                f"{bbox_info['observed_shape']}; bbox-diagonal metrics will be "
                "unavailable for this sequence. Torso-normalized primary metrics "
                "and temporal metrics remain scoreable.",
                flush=True,
            )

        for condition in conditions:
            model_fp = fit_metadata["models"][condition]["model_fingerprint"]
            pred_path = prediction_dir / f"{sequence}_{condition}.npz"
            prediction = _load_prediction_file(
                pred_path, sequence, condition, model_fp, names
            )
            sizes = prediction["sizes"].astype(float)
            gt_xy = gt_data["gt_xy"]
            gt_vis = gt_data["gt_vis"]
            if gt_xy.shape[0] != len(sizes):
                raise ValueError(f"Prediction/GT frame count mismatch for {sequence}/{condition}.")
            if not np.all(np.isfinite(sizes)) or (sizes <= 0).any():
                raise ValueError(f"Invalid frame sizes in prediction file {pred_path}.")

            masks = ground_truth_masks_and_scales(
                gt_xy, gt_vis, gt_data["bbox_xyxy"], sizes
            )
            candidates = {
                name: prediction[f"candidate__{name}"].astype(float)
                for name in names
            }
            errors, scoreable = candidate_error_targets(
                candidates,
                gt_xy,
                masks["valid_gt"],
                masks["torso_scale"],
                names,
            )
            width, height = int(sizes[0, 0]), int(sizes[0, 1])
            temporal_valid = temporal_ground_truth_mask(
                gt_xy, gt_vis, width=width, height=height
            )
            diagonal = float(np.hypot(width, height))
            info = {
                "gt_xy": gt_xy,
                "valid_gt": temporal_valid,
                "diagonal": diagonal,
            }
            item = {
                "raw": candidates["raw"],
                "candidates": candidates,
                "errors": errors,
                "scoreable": scoreable,
            }

            method_choices: dict[str, np.ndarray] = {
                f"fixed_{name}": np.full(
                    scoreable.shape, index, dtype=np.int64
                )
                for index, name in enumerate(names)
            }
            method_choices.update({
                "spatial_only_fixed_margin_0.01": prediction["spatial_choices"].astype(np.int64),
                "nested_first_order_constant": prediction["first_order_choices"].astype(np.int64),
            })
            selected_pattern_params = fit_metadata["selected_parameters"][condition]["pattern_second_order"]
            positive_pattern_weight_selected = (
                float(selected_pattern_params["temporal_weight"]) > 0.0
                and not selected_pattern_params.get("selection", {}).get("fallback")
            )
            if positive_pattern_weight_selected:
                method_choices.update({
                    "nested_first_order_matched_rho": prediction[
                        "first_order_matched_rho_choices"
                    ].astype(np.int64),
                    "nested_pattern_second_order": prediction[
                        "pattern_second_order_choices"
                    ].astype(np.int64),
                })

            method_metrics: dict[str, dict[str, float]] = {}
            method_poses: dict[str, np.ndarray] = {}
            for method, choices in method_choices.items():
                if choices.shape != scoreable.shape:
                    raise ValueError(f"Invalid choice shape for {sequence}/{condition}/{method}.")
                metrics, pose = _evaluate_choices(
                    item, choices, names, info, args.fps
                )
                method_metrics[method] = metrics
                method_poses[method] = pose
                sequence_rows.append({
                    "sequence": sequence,
                    "action": gt_data["action"],
                    "official_split": "test",
                    "condition": condition,
                    "method": method,
                    "n_frames": len(sizes),
                    "n_scoreable_points": int(scoreable.sum()),
                    **metrics,
                })

            comparison_pairs = [
                ("nested_first_order_constant", "spatial_only_fixed_margin_0.01"),
            ]
            if positive_pattern_weight_selected:
                comparison_pairs.extend([
                    ("nested_pattern_second_order", "spatial_only_fixed_margin_0.01"),
                    ("nested_pattern_second_order", "nested_first_order_constant"),
                    ("nested_pattern_second_order", "nested_first_order_matched_rho"),
                    ("nested_first_order_matched_rho", "nested_first_order_constant"),
                ])
            for method, baseline in comparison_pairs:
                common = _common_temporal_support(
                    temporal_valid, method_poses[baseline], method_poses[method]
                )
                base_temporal = temporal_metric_values(
                    method_poses[baseline],
                    gt_xy,
                    temporal_valid,
                    diagonal,
                    args.fps,
                    support=common,
                )[0]
                method_temporal = temporal_metric_values(
                    method_poses[method],
                    gt_xy,
                    temporal_valid,
                    diagonal,
                    args.fps,
                    support=common,
                )[0]
                comparison = f"{method}_minus_{baseline}"
                for metric in SPATIAL_METRIC_NAMES:
                    paired_rows.append({
                        "sequence": sequence,
                        "action": gt_data["action"],
                        "condition": condition,
                        "comparison": comparison,
                        "metric": metric,
                        "delta": method_metrics[method][metric] - method_metrics[baseline][metric],
                        "n_common_temporal_triples": int(common.sum()),
                    })
                for metric in TEMPORAL_METRICS:
                    paired_rows.append({
                        "sequence": sequence,
                        "action": gt_data["action"],
                        "condition": condition,
                        "comparison": comparison,
                        "metric": metric,
                        "delta": method_temporal[metric] - base_temporal[metric],
                        "n_common_temporal_triples": int(common.sum()),
                    })

    detail = pd.DataFrame(sequence_rows)
    paired = pd.DataFrame(paired_rows)
    summary = detail.groupby(["condition", "method"], as_index=False).agg(
        n_sequences=("sequence", "nunique"),
        n_scoreable_sequences=("pck_torso_0.20", "count"),
        pck_mean=("pck_torso_0.20", "mean"),
        mean_error_norm_mean=("mean_error_norm", "mean"),
        coverage_mean=("coverage", "mean"),
        false_correction_rate_mean=("false_correction_rate", "mean"),
        repair_fraction_mean=("repair_fraction", "mean"),
        temporal_jitter_mean=("temporal_jitter_norm_s2", "mean"),
        velocity_error_mean=("velocity_error_norm_s", "mean"),
        acceleration_error_mean=("acceleration_error_norm_s2", "mean"),
        temporal_support_coverage_mean=("temporal_support_coverage", "mean"),
        switch_rate_mean=("switch_rate", "mean"),
    )

    rng = np.random.default_rng(args.seed)
    paired_summary_rows: list[dict[str, Any]] = []
    for (condition, comparison, metric), group in paired.groupby(
        ["condition", "comparison", "metric"]
    ):
        values = group["delta"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        ci_low, ci_high = _paired_ci(values, rng, args.bootstrap_samples)
        paired_summary_rows.append({
            "condition": condition,
            "comparison": comparison,
            "metric": metric,
            "n_paired_sequences": int(len(values)),
            "delta_mean": float(values.mean()) if len(values) else float("nan"),
            "delta_ci95_low": ci_low,
            "delta_ci95_high": ci_high,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_unit": "sequence",
            "interpretation": (
                "negative favors the routed method for error metrics; "
                "positive favors the routed method for PCK/coverage"
            ),
        })
    paired_summary = pd.DataFrame(paired_summary_rows)

    detail.to_csv(fit_dir / "official_test_sequence_metrics.csv", index=False)
    summary.to_csv(fit_dir / "official_test_summary.csv", index=False)
    paired.to_csv(fit_dir / "official_test_paired_by_sequence.csv", index=False)
    paired_summary.to_csv(fit_dir / "official_test_paired_summary.csv", index=False)

    scoring_metadata = {
        "protocol": "single frozen official Penn Action test scoring pass",
        "fit_fingerprint": fit_metadata["fit_fingerprint"],
        "test_sequences": test_ids,
        "n_test_sequences": len(test_ids),
        "bbox_annotation_issues": bbox_annotation_issues,
        "n_sequences_with_bbox_metrics_unavailable": len(bbox_annotation_issues),
        "conditions": conditions,
        "candidate_order": names,
        "official_test_split_read": True,
        "test_predictions_were_frozen_before_test_annotations_were_loaded": True,
        "test_annotations_used_for": "final metric computation only; no model fitting, candidate generation, or hyperparameter selection",
        "methods_scored": list(detail["method"].drop_duplicates()),
        "metrics": [
            "torso-normalized PCK@0.20",
            "torso-normalized mean localization error",
            "prediction coverage",
            "false-correction rate",
            "repair fraction",
            "temporal jitter",
            "velocity error",
            "acceleration error",
            "temporal support coverage",
            "candidate switch rate",
        ],
        "temporal_normalization": "image diagonal; separate from torso-normalized spatial localization metrics",
        "fps_assumed": args.fps,
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "unit": "sequence",
            "interval": "two-sided percentile 95% CI",
        },
        "results": {
            "sequence_metrics": "official_test_sequence_metrics.csv",
            "summary": "official_test_summary.csv",
            "paired_sequence_deltas": "official_test_paired_by_sequence.csv",
            "paired_bootstrap_summary": "official_test_paired_summary.csv",
        },
        "limitations": [
            "The trained spatial selector and pattern prior use the selected 30-sequence subset of official Penn Action training data, not the full training split.",
            "Penn Action temporal annotations are an evaluation target, not biomechanical ground truth.",
            "The routing objective is offline/non-causal.",
            "This scoring pass is confirmatory for the frozen protocol; test results must not be used to retune hyperparameters.",
        ],
        "runtime_seconds": round(time.time() - started, 2),
    }
    _write_json(score_meta_path, scoring_metadata)
    print("\n=== Official test sequence-macro summary ===")
    print(summary.round(5).to_string(index=False))
    print("\n=== Official test paired sequence-bootstrap comparisons ===")
    print(paired_summary.round(5).to_string(index=False))
    print(f"\nOfficial test scoring complete. Results: {fit_dir}")
    print("Do not use these test results to retune the frozen protocol.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("fit", help="training-only CV selection and final refit")
    fit.add_argument("--source-out", type=Path, default=Path("outputs/selective_repair_crossfit"))
    fit.add_argument("--dataset-root", type=Path, default=Path("data/external/Penn_Action"))
    fit.add_argument("--fit-dir", type=Path, default=Path("outputs/final_official_evaluation"))
    fit.add_argument("--spatial-ridge", type=float, default=None)
    fit.add_argument("--fps", type=float, default=30.0)
    fit.add_argument("--max-pattern-centers-per-sequence", type=int, default=64)
    fit.add_argument("--inner-folds", type=int, default=3)
    fit.add_argument("--temporal-weights", default="0,0.1,0.5")
    fit.add_argument("--switch-penalties", default="0,0.005")
    fit.add_argument("--pck-tolerance", type=float, default=0.005)
    fit.add_argument("--minimum-coverage", type=float, default=0.90)
    fit.add_argument("--maximum-false-correction-increase", type=float, default=0.01)
    fit.add_argument("--maximum-temporal-support-drop", type=float, default=0.01)
    fit.add_argument("--maximum-sequence-pck-drop", type=float, default=0.02)
    fit.add_argument("--maximum-sequence-false-correction-increase", type=float, default=0.01)
    fit.add_argument("--maximum-single-sequence-false-correction-increase", type=float, default=0.01)
    fit.add_argument("--minimum-sequence-guardrail-support", type=float, default=0.70)
    fit.add_argument("--bootstrap-samples", type=int, default=10000)
    fit.add_argument("--seed", type=int, default=20261128)

    infer = commands.add_parser("infer", help="frozen predictions on all official test videos; labels remain unopened")
    infer.add_argument("--dataset-root", type=Path, default=Path("data/external/Penn_Action"))
    infer.add_argument("--fit-dir", type=Path, default=Path("outputs/final_official_evaluation"))

    score = commands.add_parser("score", help="open test annotations and score the already-frozen predictions")
    score.add_argument("--dataset-root", type=Path, default=Path("data/external/Penn_Action"))
    score.add_argument("--fit-dir", type=Path, default=Path("outputs/final_official_evaluation"))
    score.add_argument("--fps", type=float, default=30.0)
    score.add_argument("--bootstrap-samples", type=int, default=10000)
    score.add_argument("--seed", type=int, default=20261219)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "fit":
        if args.fps <= 0 or args.max_pattern_centers_per_sequence < 8:
            parser.error("--fps must be positive and max pattern centers must be >=8")
        if args.inner_folds < 2 or args.bootstrap_samples < 100:
            parser.error("at least 2 CV folds and 100 bootstrap samples are required")
        if args.pck_tolerance < 0 or not 0 < args.minimum_coverage <= 1:
            parser.error("invalid PCK tolerance or minimum coverage")
        if not 0 < args.minimum_sequence_guardrail_support <= 1:
            parser.error("minimum sequence guardrail support must be in (0,1]")
        for value in (
            args.maximum_false_correction_increase,
            args.maximum_temporal_support_drop,
            args.maximum_sequence_pck_drop,
            args.maximum_sequence_false_correction_increase,
            args.maximum_single_sequence_false_correction_increase,
        ):
            if value < 0:
                parser.error("guardrail allowances must be non-negative")
        return fit_final_models(args)
    if args.command == "infer":
        return infer_official_test(args)
    if args.command == "score":
        if args.fps <= 0 or args.bootstrap_samples < 100:
            parser.error("--fps must be positive and bootstrap samples must be >=100")
        return score_official_test(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
