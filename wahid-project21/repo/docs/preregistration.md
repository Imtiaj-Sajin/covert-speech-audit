# Preregistration: Confound-invariant decoding of covert picture naming from MEG

Status: draft, to be registered on OSF before any held-out result is computed.
Author: Esme Moula Chowdhury Abha

## 1. Hypotheses
- **H1.** Object identity (6 classes) can be decoded above permutation chance from the
  silent-naming step (4–6 s) on held-out runs.
- **H2.** Random epoch-level splits, as used in the base study (Patashov et al., 2026), give higher
  accuracy than leave-one-run-out splits for the same pipeline.
- **H3.** Part of silent-naming decoding is explained by carryover from the picture (0–2 s) and
  action-imagery (2–4 s) steps.
- **H4.** The confound-invariant model retains above-chance decoding while passing checks C1–C4.

## 2. Data
- **D1 (primary):** MEG picture naming, Zenodo 10.5281/zenodo.15789569 (CC BY 4.0): 7 participants,
  6 objects, 4 runs each, about 50 repetitions per object. Each 8 s trial: picture (0 s), "*" imagine
  action (2 s), "**" silent naming (4 s), "***" overt naming (6 s).
- **D2:** MegNIST (Hugging Face pnpl/MegNIST, pinned commit hash).
- **D3:** Inner speech EEG, OpenNeuro ds003626.
- No participant or trial is excluded except by the predefined artefact rule in Section 4.

## 3. Primary outcome
Single-trial balanced accuracy for the 6 objects in the silent-naming window, leave-one-run-out
within participant, averaged over runs, then over participants.

## 4. Preprocessing (fixed in advance)
Resample to 500 Hz (as in the base study), band-pass 0.1–40 Hz for the main analysis, remove channels
flagged as noisy, epoch each step from −0.2 to 2.0 s relative to its cue. Epochs whose peak-to-peak
amplitude exceeds the 99th percentile of the training fold are excluded. All fitted statistics are
computed on training folds only.

## 5. Splits
- D1: leave-one-run-out (4 folds) within each participant; leave-one-participant-out (7 folds).
- D1 comparison: random epoch-level 80/20 split, as in the base study.
- D2: leave-one-run-out (12 folds) and leave-one-day-out (4 folds).
- D3: leave-one-session-out and leave-one-participant-out.

## 6. Models
(a) Base-study pipeline (SVM on 200–400 ms features), (b) Riemannian tangent-space logistic
regression, (c) EEGNet, (d) encoder without confound terms, (e) encoder with each term alone,
(f) full model. Hyperparameters, including the loss weights, are chosen by nested validation on
training folds only, from this grid: lambda_s, lambda_t, lambda_c in {0, 0.1, 0.3, 1.0}.

## 7. Validity checks (all required)
- **C1** Off-window: decode the 200 ms before picture onset, labelled with the upcoming object.
  Must be at chance.
- **C2** Carryover: decoders trained on the picture and action-imagery steps, tested across the
  silent-naming window. Silent-naming information must remain where transfer is at chance.
- **C3** Noise: Gaussian and phase-randomised surrogates. Must be at chance.
- **C4** Articulation: the >30 Hz envelope control must be at chance.

## 8. Statistics
Chance from 1000 label permutations within each training fold; 95% bootstrap confidence intervals;
model comparisons by Wilcoxon signed-rank across participants (D1, D3) or held-out runs (D2) with
Holm correction; alpha = 0.05.

## 9. Decision rule
A result is attributed to covert naming only if it exceeds the permutation chance level and passes
C1–C4. Results that fail are reported, not removed.

## 10. Amendment (2026-10-29): MEG-native backbone
Added after all EEGNet-based results were known and before any run of the new backbone.

- **Reason.** The proposed decoder was built on EEGNet (Lawhern et al., 2018), an EEG architecture.
  It is replaced as the primary backbone by a MEG-native Conformer encoder after MEGConformer
  (de Zuazo et al., 2025, arXiv:2512.01443; LibriBrain 2025 phoneme-track winner), implemented in
  `code/model.py` (`MEGConformerEncoder`). EEGNet is kept as a baseline.
- **Size selection (fixed now).** Two sizes are compared on the *picture* step only (positive
  control), leave-one-block-out, seeds 0-2, no confound terms: small (2 blocks, width 64, 4 heads)
  and base (4 blocks, width 144, 4 heads). The size with the higher mean picture balanced accuracy
  is used for every later run; ties (difference < 1 point) go to the smaller model. Silent-naming
  results play no part in the choice. Optimiser settings follow MEGConformer (AdamW, lr 1e-4,
  weight decay 5e-2); all other training settings are unchanged.
- **Runs with the chosen size.** Picture and overt positive controls; silent naming plain,
  + articulation, + adversaries (with probes), + carryover, full model (5 seeds each); Nieto and
  MegNIST plain and full. Statistics, checks and decision rule as in Sections 7-9.
- **If the picture control fails** (mean picture accuracy not above the EEGNet encoder's minus
  3 points), this is reported, and the EEGNet-based results remain the primary ones.
- **Stage 1 outcome (2026-10-29).** Mean picture accuracy over 7 participants and 3 seeds: small
  25.1%, base 25.2% (EEGNet encoder 26.3%). Difference < 1 point, so the small model is used; the
  picture control passes (within 3 points of EEGNet).

## 11. Exploratory additions (2026-11-03 to 2026-11-06), after all main results were known
These analyses were not planned and are reported as exploratory.
- **Latency-tolerant decoder.** Shrinkage LDA on sliding windows, log-posteriors summed over
  latencies (`code/latency_decoder.py`). Window length (0.5, 1, 1.5 s) and pooling (sum, maximum,
  iterative best-window selection) were chosen on planted codes and the picture step only, before
  silent naming was decoded with it: 1 s windows, summed, no iteration.
- **Its assessment.** Same statistics as the planned decoders, with the Holm family extended to 19;
  whole-pipeline permutation test (100 relabellings within blocks); checks C1-C4 with the decision
  rule of Section 9; picture and action subspaces removed; trial order (objects rarely repeat on
  consecutive trials); the same checks for shrinkage LDA, to give them p-values.
- **Sensitivity of the full proposed decoder** to the planted codes of the sensitivity analysis
  (`code/sensitivity_deep.py`, three seeds), and a **planted carryover test** of the carryover
  penalty (`code/robustness.py --test C`, penalty weights 0.3-100, amplitudes 3 and 1). Completed
  2026-11-10: seven participants, three seeds each, at both amplitudes.

## 12. Departures from this plan (recorded 2026-11-10, after all results were known)
Listed in full in Supplementary Table S11 of the paper. In short: preprocessing (200 Hz, 1-40 Hz
zero-phase, full trials, median + 5 MAD rejection); splits on the ten 30-trial blocks found in the
recordings instead of four runs; loss weights fixed at 0.3, nested selection kept as a supporting
analysis; C1 window -0.5 to 0 s; C4 as the articulation subspace instead of a >30 Hz envelope
(the 40 Hz low-pass leaves no band to test); test-label permutations on fixed predictions, group
permutation test with Holm, t-intervals, TOST and Bayes factors; added decoders, of which filter-bank
and XDAWN tangent space were chosen from an exploratory screen on silent naming
(`code/explore_silent.py`); EEGNet results presented first although Section 10 named the Conformer
as primary; MegNIST and Nieto protocols fixed after the MEG results. This plan was never
registered on OSF. A causal-filter control (`code/prepare.py --causal`) was added after an internal
review.

## 13. Revision after a second review (2026-11-10 to 2026-11-12, after all results were known)
- Statistics: one set of 10,000 within-block permutations per participant, restricted to the
  observed rate of immediate object repeats and shared by every decoder and check; fixed- and
  random-effects group tests; max-T correction within a confirmatory family (this plan's decoders,
  including broadband tangent space, and the MEG-native backbone of Section 10), a secondary family
  (other decoders and every feature set of the exploratory screen), and the exploratory decoder.
- Checks: phase-randomised surrogates became a diagnostic, not a veto; surrogates are drawn
  repeatedly; the articulation check compares the articulation components with random spatial
  components. A specificity simulation (`code/specificity.py`) plants genuine codes.
- Controls: speech onset from the voice-key pulse (`code/speech_onset.py`), cue timing
  (`code/cue_timing.py`), the band-pass applied to trials cropped at the overt cue
  (`code/prepare_cropped.py`), checks for the tangent-space decoders (`code/tangent_checks.py`).
- The participant split now fits channels and rejection on training data only.

