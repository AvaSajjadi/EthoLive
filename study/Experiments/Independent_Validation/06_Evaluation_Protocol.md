# Locked evaluation protocol, version 1 (written 2026-11-27, before any delay-ladder output was compared with Task 2 labels)

This is an internal, time-stamped protocol with file fingerprints (`lock_manifest.json`). It was **not** registered with
an external registry and must not be called a preregistration.

## What the data are, and are not
- **CalMS21 Task 2** (train and test files, 77 videos, 5 annotator styles). Its labels were read once before, on
  2026-11-02, to score the zero-delay EthoLive 0.4, MouseScope 0.1 and a linear baseline. No delay ladder, calibration,
  stopping policy, reward, budget or method choice has used it. It is therefore **held out from this study's
  development, but previously examined**. It is not untouched.
- The videos differ from Task 1 by keypoint fingerprints (`results/external_test/calms21_task2_overlap.csv`). They come
  from the same laboratory setup; animal identity across tasks is not known to us. This is not a new-laboratory test.
- **CalMS21 Task 1 test** (19 videos): secondary only. Its labels were read twice before.
- No unexamined mouse recording with compatible keypoints and the same behaviours is available locally.

## Development (already done, 14 Task 1 validation sessions)
16 methods were compared by two-fold cross-fitting. These sessions also selected the networks' training epochs.
The primary method was chosen as the highest development macro F1 near a 3-frame mean delay:
`history_accuracy_stopping` (0.815; calibrated threshold 0.794; fixed 3 frames 0.772; same rule with a linear
regressor 0.794; the F1-aware variant 0.800). Choosing the best of 16 makes the development value optimistic.

## Locked evaluation
- Networks: the existing mouse ladder (delays 0, 3, 6, 10, 15, 31 frames; 3 seeds each). No retraining.
- Preprocessing: `causal_preprocessing`.
- Policies: fitted once on all 14 development sessions; every budget knob chosen there. Nothing is fitted on evaluation data.
- Primary method and budget: `history_accuracy_stopping`, 3-frame (0.1 s) development budget.
- Primary metric: macro F1 over attack, investigation and mount, pooled over frames.
- Primary comparisons (Task 2): against (H1) `calibrated_confidence_threshold` at the same budget and (H2) the fixed
  3-frame classifier.
- Frames: labelled frames for which all six delays have an output.
- Uncertainty: paired percentile bootstrap resampling whole videos, 10,000 resamples, fixed seed; two-sided bootstrap
  p-values with Holm correction over H1 and H2.

## Interpretation, fixed in advance
- A comparison is **supported** if its difference is positive and the Holm-adjusted p < 0.05.
- H2 supported but not H1: adaptive waiting helps over a fixed delay, but the history method is not shown to be better
  than a confidence threshold.
- Neither supported: the development advantage did not transfer, and the paper says so.
- A difference whose interval includes 0 is not evidence of equivalence.
- Realized delays are reported for every method. If the primary method's mean delay exceeds a comparator's by more than
  0.5 frame (0.017 s), that comparison is described as **not delay-matched**, and the comparator's measured
  F1-versus-delay curve is also reported, interpolated only between measured points.

## Secondary and exploratory (reported, not used for claims of success)
All other methods and budgets (1, 2, 3, 6, 10 frames); per-class precision, recall, F1 and delay; per annotator and per
video results; Task 1 test; calibration; per-seed ladders; the full F1-versus-delay curves. No multiplicity correction
is applied to these. Anything designed after the Task 2 scores are seen is exploratory.
