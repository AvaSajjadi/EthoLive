# Replication on a non-animal task: protocol (written before any label of this dataset was loaded)

Written after the mouse results were known; its method choices are carried over from them. Internal record, not an
external registration.

**Data.** UCI HAPT (dataset 341, v2.1; Reyes-Ortiz et al., Neurocomputing 2015; non-commercial use only): waist
smartphone, 3-axis accelerometer and gyroscope at 50 Hz, per-sample labels for 6 activities and 6 short postural
transitions. Only the raw signals and RawData/labels.txt are used. Unlabeled samples are not scored.
**Subjects.** The dataset's official 9 test subjects (2, 4, 9, 10, 12, 13, 18, 20, 24) are the locked test. Of the other
21 (sorted), every third is development (7 subjects); the remaining 14 train the networks. None of this dataset has been
used in this project before.
**Ladder.** Same network as the animal study (linear frame branch + dilated causal convolutions, width 64, dilations
1,2,4,8,16, 63-sample window = 1.26 s), 6 raw channels standardized on training subjects, random initialization. Delays
0, 5, 10, 17, 25, 52 samples (the same 0, 0.1, 0.2, 0.33, 0.5, 1.03 s). 3 seeds per delay, class-balanced cross-entropy,
AdamW 1e-3, weight decay 1e-4, 32 windows of 256, 300 updates per epoch, at most 40 epochs, patience 6 on development
macro F1 over the 12 classes.
**Policies.** No choice is made on this dataset. Primary: history_accuracy_stopping with the animal study's settings,
budget 0.1 s (5 samples). All policies are fitted on the development subjects and applied unchanged to the test
subjects. Comparators: calibrated_confidence_threshold, fixed 5 samples. Also reported (secondary): uniform finite-state,
history ridge, patience, CALIMERA-style and ECONOMY-gamma-style reimplementations, boosted fixed delay.
**Metric.** Macro F1 over the 12 classes, pooled over test samples with an output at every delay.
**Tests** (paired bootstrap over the 9 test subjects, 10,000 resamples, seed 20261127; two-sided; Holm within family).
 Family A (method replication): H1 primary - threshold > 0;  H2 primary - fixed > 0.
 Family B (does an average delay hide rare-event delay?):
   H3 for the primary policy, mean delay on true transition samples - mean delay on true non-transition samples > 0;
   H4 median time from the onset of a true transition bout to the emission of its first correctly labeled sample,
      primary - fixed 5 samples > 0 (over bouts that each policy finds).
Supported = difference in the stated direction with Holm p < 0.05. Nine subjects give wide, coarse intervals; a
non-supported test is not evidence of no effect. Realized delays are reported; a mean-delay excess over a comparator of
more than 0.017 s makes that comparison "not delay-matched". The test labels are scored once.
