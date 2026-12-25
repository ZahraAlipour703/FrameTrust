# Pairwise Correction-Benefit Experiment

**Status:** training-only exploratory experiment. The official Penn Action test split is not opened or modified.

## Motivation

The existing candidate-error regressor predicts the absolute localization error of each repair method. Its out-of-fold audit showed weak candidate ranking and systematic error-estimation bias. This experiment changes the target from absolute candidate error to two explicit pairwise decisions relative to the raw observation:

1. **Benefit:** does this repair reduce clipped torso-normalized localization error by at least 0.02?
2. **Harm:** does it turn a raw observation that was PCK-correct at 0.20 into an incorrect observation, or worsen normalized localization error by at least 0.05?

This is a narrower hypothesis than predicting which of six candidates has the lowest absolute error. The model is intended to estimate whether a particular intervention is worth applying.

## Cohort and leakage control

- Reuse the original 30 sequence-condition feature caches after verifying their recorded cache signature.
- Expand the cohort to up to five QC-approved sequences per action from the official Penn Action **training** split. Existing sequences are retained; only newly sampled sequences require MediaPipe inference.
- Split by complete sequence into five action-stratified folds. Every evaluated sequence is predicted by models trained on different sequence IDs.
- Use a maximum of 1,200 scoreable frame/joint rows per training sequence, sampled deterministically. Each training sequence receives equal total loss weight so longer videos do not dominate.
- Exclude sequences with no scoreable torso-normalized points from model fitting/evaluation and record them in metadata.
- Ground-truth coordinates are used only to construct training labels and evaluation metrics. They are not included in feature vectors. The action label is used only to stratify folds.

The inference feature representation, candidate order, and landmark mapping are held consistent with the existing FrameTrust experiment. New inference uses the existing default settings: confidence threshold 0.35, 30 fps, missing-observation interval 5, One Euro parameters 1.0/0.007/1.0, and Savitzky–Golay window 5/order 2. The source cache signature is checked before any cached arrays are reused.

## Model

A multi-output L2-regularized logistic regression predicts two scores for each non-raw candidate: a benefit score and a harm score. The classifier is trained separately for each corruption condition, using only training sequences outside the current validation fold.

For candidate k, let e0 be the raw clipped torso-normalized error and ek the candidate error. Missing candidate outputs are assigned error 1 by the established target-generation function.

- Benefit label: 1 when e0 − ek is at least 0.02.
- Harm label: 1 when raw was PCK-correct at 0.20 and the candidate becomes incorrect, or when e0 − ek is at most −0.05.

The primary, prespecified decision rule accepts a candidate only when its predicted benefit score is at least 0.60 and predicted harm score is at most 0.10. Among eligible candidates, it chooses the largest value of benefit probability minus 2 times harm probability. If no repair qualifies, it abstains and retains raw pose.

These classifier outputs are scores interpreted as probabilities by the logistic link; their calibration is not assumed. Brier score, log loss, AUC, precision/recall, and sequence-level confidence intervals are reported to audit them.

## Baselines and metrics

Compare the pairwise selector with all existing fixed candidate methods:

- raw
- linear interpolation
- missing-only interpolation
- confidence-aware repair
- One Euro filtering
- Savitzky–Golay filtering

Report sequence-macro PCK@0.20, clipped normalized mean error, prediction coverage, false-correction rate, repair fraction, beneficial-correction fraction, harmful-correction fraction, and actual mean error gain over raw. Missing predictions remain PCK failures.

The false-correction rate keeps the previous definition: among raw points that were finite and PCK-correct, the fraction that the selected method makes PCK-incorrect. The broader harmful-correction label also includes substantial error increases that remain under the PCK threshold.

Paired 95% percentile bootstrap intervals resample whole sequences. Intervals are exploratory and are not multiplicity-adjusted.

## Threshold sensitivity

The script also reports a descriptive grid over benefit thresholds 0.40–0.80 and maximum harm scores 0.05–0.20. This sweep is diagnostic only. Do not choose the final operating point from this same out-of-fold sweep. The primary 0.60/0.10 rule is the fixed reference operating point for this run.

## Interpretation and decision

This experiment is informative even if it fails. There are three separate questions:

1. Can the model distinguish genuinely beneficial from harmful candidate changes (AUC, Brier, log loss)?
2. Does its selective policy improve the localization/coverage/false-correction trade-off against the strongest fixed baselines?
3. Does the relationship hold across corruption conditions and actions, rather than being driven by missing-observation frames?

A promising result is not sufficient for a final generalization claim. It would still require a locked protocol and a single final evaluation on the previously reserved official test split. If the benefit/harm classifiers remain weak or the selective policy does not improve on fixed baselines, retain the simpler baseline and report the negative result rather than adding model complexity.

## Outputs

- sequence_cohort.csv: retained cached sequences, newly inferred sequences, action, and torso scoreability.
- pairwise_classifier_by_sequence.csv / pairwise_classifier_summary.csv: benefit/harm classification quality.
- pairwise_sequence_metrics.csv / pairwise_condition_summary.csv: selected method and fixed-baseline performance.
- pairwise_action_summary.csv / pairwise_classifier_by_action.csv: descriptive action-specific performance and benefit/harm classifier quality.
- pairwise_paired_comparison.csv: paired sequence-bootstrap differences against each fixed candidate.
- pairwise_operating_point_sweep.csv: descriptive operating-point sensitivity.
- pairwise_fold_models.csv: per-fold optimizer diagnostics.
- run_metadata.json: split, sequence IDs, source-cache fingerprint, target definitions, inference settings, thresholds, and limitations.

The new-sequence feature cache is saved under feature_cache_new_sequences/ and should remain local. It is not needed to read the aggregate result tables.
