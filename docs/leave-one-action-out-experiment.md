# Leave-one-action-out generalisation experiment

**Status:** development experiment. It reuses the completed pairwise-benefit feature cache and does not access the official Penn Action test split.

## Research question

Does the pairwise benefit/harm selector generalise to an action category that was completely absent from training?

The previous five-fold action-stratified sequence cross-validation prevents sequence overlap, but places examples of each activity in both training and validation. It estimates generalisation to unseen clips from represented activities, not unseen activities.

## Frozen protocol

- Use the exact same 66 scoreable Penn Action training sequences and five corruption conditions as the completed pairwise-benefit experiment.
- Hold out one complete action category at a time. Every sequence belonging to that action is validation data; none contributes to that fold's training data.
- Fit one condition-specific model per held-out action and condition, using all scoreable training sequences from the other 14 actions.
- The action label is used only to define the split. It is not a model feature.
- Reuse the already computed feature, candidate-error, scoreability, and candidate-finiteness caches. No new MediaPipe inference is required.
- Freeze the feature representation, candidate definitions, target deltas, logistic-regression regularisation, training-point cap, and selector thresholds from the source run.
- Keep the benefit threshold at 0.60, maximum harm probability at 0.10, and harm cost at 2.0. No operating-point sweep or threshold selection is performed.
- Compare the selector with raw pose and all fixed post-processing candidates.
- Compute paired confidence intervals by resampling complete held-out action groups, not individual frames or joints. Intervals are exploratory and not multiplicity-adjusted.

## Outputs

- **pairwise_action_macro_summary.csv:** primary equal-action-weighted summary across the 15 held-out activities.
- **pairwise_action_summary.csv:** per-action performance for each condition and method.
- **pairwise_paired_comparison.csv:** selector-minus-baseline differences with action-bootstrap 95% intervals.
- **pairwise_classifier_summary.csv:** action-macro benefit/harm classifier metrics.
- **pairwise_classifier_by_action.csv** and **pairwise_classifier_by_sequence.csv:** detailed classifier performance.
- **pairwise_fold_models.csv:** one fit diagnostic per held-out action and condition.
- **pairwise_sequence_metrics.csv**, **pairwise_condition_sequence_macro.csv**, **sequence_cohort.csv**, and **run_metadata.json:** sequence-level results and provenance.

## Interpretation

A positive result would support transfer to unseen Penn Action activities, but it would still be internal cross-validation on one dataset. It would not establish transfer to different cameras, annotation conventions, or real-world corruption. A negative result would be informative: it would indicate that the current correction cues rely substantially on activity-specific training examples.

The final official test split remains reserved. An external-dataset validation is a separate subsequent experiment, not part of this action-held-out analysis.
