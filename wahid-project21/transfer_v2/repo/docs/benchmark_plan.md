# Decoder benchmark: rules fixed before any result

Written 2026-11-25, before any benchmark model was trained.

## Conditions (scope A)
MEG picture step (0-2 s), MEG overt naming (6-8 s), KaraOne overt speech (5.05-7.05 s), KaraOne prompt
(-2-0 s). Same held-out units as AlignEEG: leave-one-block-out (MEG 10 blocks; KaraOne 5 blocks within
sections). Metric: balanced accuracy on the held-out block, averaged per participant; group statistics
as in the paper (paired one-sided Wilcoxon against AlignEEG and LDA).

## Models
1. Classical and Riemannian (CPU): shrinkage LDA on 100 ms bins and on log band power; linear SVM;
   L2 logistic regression; xDAWN + tangent space + logistic regression; tangent space + logistic
   regression; filter-bank tangent space; minimum distance to Riemannian mean.
2. Task-specific deep networks from braindecode 1.8.1 that take (channels x time) trials and output
   class scores: every model of the library except those built for sleep staging, EMG, pose or a fixed
   channel montage, trained from scratch per participant.
3. EEG foundation models with published pretrained weights in braindecode 1.8.1 (LaBraM, CBraMod, EEGPT,
   BIOT, BENDR, SignalJEPA, CodeBrain, EEGDINO), fine-tuned per participant. EEG only (KaraOne): they are
   pretrained on scalp-EEG electrode positions, which MEG sensors do not have. Each receives the sampling
   rate and channel set its pretraining used (resampling; channel subset by name where the model has a
   fixed montage).
4. AlignEEG (code/aligneeg.py), as already run.

## One training recipe for all neural models
Input: the condition window; robust per-channel scaling fitted on the training blocks (no alignment, so
that baselines are as published). Validation: the last training block (early stopping). AdamW, batch 32,
learning rate 1e-3 (task models) or 1e-4 (foundation models, full fine-tuning), weight decay 1e-2,
cross-entropy, at most 100 epochs, patience 15, seed 0. No model receives tuning on held-out blocks;
models are not tuned individually. A model that cannot be built for a condition (input size or montage
requirements) is listed as not applicable, with the reason.

## Report
Every model and condition, whatever the outcome, in one table and one figure; AlignEEG's rank among them.

## Amendment, 2026-11-26 (compute, not tuning)
Each model has at most 60 min per participant (all folds). A model that exceeds it is reported as "did
not finish within 60 min" for that participant. Reason: STEEGFormer ran for more than an hour on one
KaraOne participant without finishing a fold set. The slowest model that had finished took 43 min, so
no completed result is affected.

## Amendment 2, 2026-11-26 (compute, not tuning)
A model that exceeds the 60-min limit for one participant of a condition is not run for the remaining
participants of that condition and is reported as "did not finish within 60 min" for the condition.
Reason: STEEGFormer exceeded the limit on the first KaraOne and MEG participants it was run on; running
it for every participant would have taken about 40 GPU hours without a result.
