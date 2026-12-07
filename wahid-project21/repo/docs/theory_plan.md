# Two mechanistic analyses, fixed before they were computed

Written 2026-11-26, before any of the quantities below was computed.

## T1. Euclidean alignment acts through regularisation
AlignEEG whitens all trials of a fold with one matrix, W = C^-1/2, C the mean spatial covariance of the
training trials (code/pooled.py: prepare). An unregularised linear discriminant is invariant to an
invertible linear transform of its features, so whitening alone cannot change its decisions. Shrinkage LDA
shrinks the feature covariance toward a scaled identity; after whitening, the identity corresponds to the
training covariance in sensor space, so alignment changes the shrinkage target from isotropic to
data-shaped.

Predictions:
1. Dose response. For shrinkage LDA on 100 ms bins of the whole window with fixed shrinkage
   lambda in {0.001, 0.01, 0.1, 0.3, 0.6, 0.9}, the alignment gain (aligned minus plain balanced accuracy,
   leave-one-block-out, same folds and preprocessing as AlignEEG) is near zero at lambda = 0.001 and
   increases with lambda.
2. Anisotropy. Across participants, the gain with Ledoit-Wolf shrinkage increases with the anisotropy of
   the training spatial covariance after robust scaling, measured as 1 - sphericity,
   sphericity = (tr C)^2 / (p tr C^2). Test: Spearman correlation over all participant-condition pairs.
Conditions: MEG picture and overt naming, KaraOne overt speech and prompts.
Prediction 1 fails if the gain at lambda = 0.001 is as large as at high lambda; prediction 2 fails if the
correlation is absent or negative.

## T2. Segment leakage follows from within-trial stationarity
Random splits of one-second segments put segments of the same trial on both sides. The inflation this
causes should grow with the share of feature variance that segments of one trial have in common.

Measure: for each participant, dataset (MEG, FEIS, KaraOne, Chisco) and feature family (100 ms bin means,
log band power) of the imagined window, ICC(1) of each feature across the segments of a trial (one-way
random effects, trial as group), averaged over features. Inflation: balanced accuracy with segments split
at random minus with segments held out by block (results/audit_*_participants.csv).

Prediction: inflation increases with ICC (Spearman over participant-dataset-feature points, and within each
feature family); band power has higher ICC than bin means. Fails if the correlation is absent or negative.

Both analyses are reported whatever the outcome.

## Amendment, same day, still before any computation
- T1: exact invariance needs a full-rank feature covariance. The 100 ms bin features have more dimensions
  (600-1,300) than training trials (130-270), so even small shrinkage acts in the null space and need not
  give zero gain. Added control where invariance holds exactly: the window mean of each channel (62-64
  features), same lambdas. Prediction for the control: gain near zero at lambda = 0.001.
- T2: the datasets differ in their number of classes, so inflation is expressed relative to chance,
  (random - block) / chance; the difference in points is reported as well.

## T2b. Out-of-dataset prediction of leakage (written 2026-11-26, before computing)
For each dataset in turn, fit a least-squares line inflation_rel ~ ICC on the participant-feature points of
the other three datasets and predict the left-out dataset's points. Report the mean absolute error and the
Spearman correlation between predicted and observed inflation, pooled over the four held-out datasets, and
compare the error with a constant predictor (the mean inflation of the other three datasets). The rule is
useful if its error is lower than the constant predictor's in at least three of the four held-out datasets.
