# Sub-JHMDB external validation

**Status:** implementation complete; GitHub Actions pytest passes. No Sub-JHMDB inference or scoring results are claimed yet.

## Objective

Test whether the frozen pairwise benefit/harm selector trained only on Penn Action training data transfers to an independent, annotated video-pose dataset.

The external experiment is kept separate from the frozen Penn Action official test evaluation. The Sub-JHMDB test split is used only for final scoring. It must not be used to choose the MediaPipe joint mapping, fit/calibrate the selector, or change thresholds.

Sub-JHMDB contains 15 annotated joints. FrameTrust uses the 12 shoulder, elbow, wrist, hip, knee, and ankle landmarks shared by the two datasets. The annotation loader maps joints by their anatomical names and does not carry Penn Action's empirical left/right swap into the Sub-JHMDB ground truth mapping.

## Download and prepare the dataset

The repository includes a safe downloader for the image archive and the six annotation JSON files referenced by MMPose:

```powershell
python scripts/download_sub_jhmdb.py --dataset-root data/external/Sub_JHMDB
```

The script downloads the image archive from `https://files.is.tue.mpg.de/jhmdb/Rename_Images.tar.gz` and the annotation archive from `https://download.openmmlab.com/mmpose/datasets/jhmdb_annotations.tar`. It checks archive member paths and rejects links/devices before extraction. It keeps the archive files under `data/external/_downloads`; image frames and annotations stay under `data/external/Sub_JHMDB`. If you already downloaded the archives, pass `--images-archive` and `--annotations-archive` instead. If the JHMDB host does not permit automated downloads from your environment, download the images from the dataset site and pass the local archive path.

A ready-to-run Google Colab workflow is available at [notebooks/FrameTrust_SubJHMDB_External_Validation.ipynb](../notebooks/FrameTrust_SubJHMDB_External_Validation.ipynb). It does **not** mount Google Drive: the Sub-JHMDB dataset, temporary outputs, and prediction cache stay under `/content`. Colab's local runtime is temporary and its contents are lost after a runtime reset.

The notebook requires one upload from the local computer: a ZIP containing the original Penn feature caches. From the FrameTrust repository folder on Windows, create it with:

```powershell
Compress-Archive -Path ".\\outputs\\selective_repair_crossfit", ".\\outputs\\pairwise_benefit_crossfit\\feature_cache_new_sequences" -DestinationPath ".\\frametrust_penn_caches.zip" -Force
```

The ZIP must contain `selective_repair_crossfit/run_metadata.json`, `selective_repair_crossfit/feature_cache/*.npz`, and `feature_cache_new_sequences/*.npz`. The notebook uploads this one ZIP into the Colab runtime and checks the expected cache directories before running. Pairwise result metadata and the sequence cohort are fetched from GitHub with the code checkout. The Sub-JHMDB dataset itself is downloaded automatically in Colab; it is not uploaded to GitHub.

## Dataset structure

Use Sub-JHMDB from the dataset publisher and the annotation package described in the MMPose dataset preparation documentation:

- Dataset reference: <https://jhmdb.is.tue.mpg.de/>
- MMPose JHMDB dataset preparation: <https://mmpose.readthedocs.io/en/latest/advanced_guides/datasets.html>
- Annotation archive referenced by MMPose: <https://download.openmmlab.com/mmpose/datasets/jhmdb_annotations.tar>

After extraction, the expected layout is:

```text
data/external/Sub_JHMDB/
├── Rename_Images/
│   ├── brush_hair/
│   │   └── <sequence>/
│   │       ├── 00001.png
│   │       └── ...
│   └── ...
└── annotations/
    ├── Sub1_train.json
    ├── Sub1_test.json
    ├── Sub2_train.json
    ├── Sub2_test.json
    ├── Sub3_train.json
    └── Sub3_test.json
```

The annotation loader accepts the standard MMPose COCO-style JSON files. If the image root is elsewhere, pass it explicitly with `--images-root`.

**Data handling:** keep the downloaded videos, extracted frames, and annotations outside Git. Check the dataset publisher's current terms before use, redistribution, or public hosting. The existence of an annotation archive does not by itself establish a license for the source images.

## Coordinate and joint conventions

MMPose's JHMDB parser uses the following 15-joint order:

`neck, belly, head, right_shoulder, left_shoulder, right_hip, left_hip, right_elbow, left_elbow, right_knee, left_knee, right_wrist, left_wrist, right_ankle, left_ankle`.

The loader extracts FrameTrust's 12 channels by anatomical name and converts the JHMDB MATLAB 1-based x/y coordinates and bbox origin to 0-based image coordinates. A keypoint is labeled when its visibility value is positive. Invisible keypoints are masked rather than treated as zero-valued coordinates.

Sub-JHMDB's MediaPipe left/right convention must be audited independently. The two candidates are:

- `direct`: MediaPipe left landmarks map to JHMDB left labels, and right to right.
- `swapped`: reverse each MediaPipe left/right pair before scoring.

The audit uses only a small sample of the **training** split. It reports sequence-macro bbox-normalized errors for both mappings, plus per-sequence and per-joint tables. The script does not create image overlays. If the difference is small, treat the mapping as inconclusive rather than deciding from a negligible aggregate difference.

## Required Penn Action cache

The external evaluator refits one final model per corruption condition using all 66 scoreable Penn Action training sequences. It never runs Penn inference again, but it does require the completed local feature cache:

- `outputs/pairwise_benefit_crossfit/run_metadata.json`
- `outputs/pairwise_benefit_crossfit/feature_cache_new_sequences/`
- The original 30-sequence source metadata and cache identified by that metadata (normally `outputs/selective_repair_crossfit/run_metadata.json` and `outputs/selective_repair_crossfit/feature_cache/`).

The aggregate CSV files committed to GitHub are not a replacement for the feature caches. Do not commit large cache directories or copy the official Penn Action test data into this experiment.

## Environment

Use Python 3.10 or 3.11 with the repository's pinned MediaPipe legacy Pose API:

```bash
python -m pip install -e ".[dev]"
```

The project constrains MediaPipe to `>=0.10.14,<0.10.31` because the current inference code uses `mp.solutions.pose`.

## Run sequence

Run commands from the repository root.

### 1. Preflight the Sub-JHMDB training split

This checks JSON schema, frame ordering, image resolution, and annotation/image correspondence on the training split. It does not run MediaPipe or fit a model. Keep the test split unopened until the final evaluation.

```bash
python scripts/evaluate_sub_jhmdb_external.py \
  --dataset-root data/external/Sub_JHMDB \
  --split-id 1 --subset train --preflight-only
```

### 2. Audit the landmark convention on train videos

```bash
python scripts/audit_sub_jhmdb_mapping.py \
  --dataset-root data/external/Sub_JHMDB \
  --split-id 1 --max-sequences 24 --frame-stride 2
```

Inspect:

- `outputs/sub_jhmdb_mapping_audit/mapping_audit_summary.json`
- `outputs/sub_jhmdb_mapping_audit/mapping_by_sequence.csv`
- `outputs/sub_jhmdb_mapping_audit/mapping_by_joint.csv`

Choose `direct` or `swapped` from this train-only audit. A borderline result requires qualitative inspection; never use the test split to settle the mapping.

### 3. Run a small end-to-end smoke test on training data

Replace `direct` below with the mapping supported by the train-only audit.

```bash
python scripts/evaluate_sub_jhmdb_external.py \
  --dataset-root data/external/Sub_JHMDB \
  --split-id 1 --subset train --smoke-only --mediapipe-mapping direct \
  --max-sequences 3 \
  --conditions clean,missing_pose_observations \
  --out outputs/sub_jhmdb_smoke
```

The smoke run checks model refitting, MediaPipe inference, feature compatibility, and scoring on a small training-split subset. Its metrics are debugging output only; they are not reported as the external-validation result. The evaluator rejects partial test-split runs.

### 4. Run the locked external evaluation

```bash
python scripts/evaluate_sub_jhmdb_external.py \
  --dataset-root data/external/Sub_JHMDB \
  --split-id 1 --subset test --mediapipe-mapping direct \
  --out outputs/sub_jhmdb_external_validation
```

Use `--resume` after an interrupted run, with the exact same arguments. The script checks its recorded configuration before reusing prediction caches. The five conditions, candidate methods, model regularisation, training-point cap, target deltas, and selector thresholds come from the recorded Penn Action run. No Sub-JHMDB threshold sweep or calibration is performed.

## Outputs

- `penn_models/`: final per-condition models fitted on Penn Action training data only.
- `penn_model_fit_diagnostics.csv`: convergence and training-row diagnostics.
- `prediction_cache/`: raw MediaPipe observations and confidence; local, mapping-specific, and reusable for resume.
- `sequence_condition_method_metrics.csv`: per-video metrics for raw, all fixed candidate repairs, and the selective selector.
- `condition_method_summary.csv`: equal-video-weighted summary by corruption and method, including torso-normalized and person-bbox-normalized scores.
- `paired_sequence_bootstrap.csv`: paired selector-versus-baseline differences, resampling complete videos.
- `run_metadata.json`: training provenance, mapping, frozen thresholds, dataset split, and limitations.

## Metrics and interpretation

The primary PCK is the existing FrameTrust project metric: PCK@0.20 normalized by the distance from the annotated left shoulder to right hip. For comparability with Penn Action, this remains the main metric. A secondary PCK@0.20 normalizes by the maximum side of the annotated person bounding box, following the common JHMDB bbox-size convention documented by MMPose. This secondary score is computed only on FrameTrust's 12 shared joints; it is therefore not the official 15-joint Sub-JHMDB benchmark score. The script also reports torso-normalized error, bbox-normalized error, both coverage values, false correction, repair fraction, beneficial and harmful repairs, and mean gain versus raw predictions.

Results are averaged per video; confidence intervals resample videos, not frames or joints. Intervals are exploratory and are not adjusted for the multiple conditions and baseline comparisons.

The external experiment tests transfer across datasets within 2D human-pose estimation. It does not establish clinical validity or real-world severe-occlusion robustness. Blur, quarter-resolution degradation, a central rectangular mask, and missing pose observations are controlled synthetic perturbations. The selector is offline/non-causal because its features use neighbouring frames.

## Leakage and freeze rules

1. Penn Action's official test outputs and annotations remain untouched.
2. Only Penn Action training caches are used for final model fitting.
3. The Sub-JHMDB training split is used for the anatomical mapping audit and a small smoke-only debugging score; it is never used to fit or calibrate the selector.
4. Sub-JHMDB test labels are used only for final scoring.
5. Do not tune model parameters, target deltas, mapping, or selector thresholds against Sub-JHMDB test results.
6. Report all five conditions, all fixed baselines, and video-level uncertainty; do not report only a favourable condition.
