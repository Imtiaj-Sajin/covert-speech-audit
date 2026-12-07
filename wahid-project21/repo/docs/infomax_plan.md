# High-gamma information-maximisation analysis: plan fixed before results

Written 2026-12-04, while the Kaggle run `ci-infomax-highgamma` was still running and before any of its
results had been seen. Code: `code/prepare_highgamma.py`, `code/infomax_decode.py` (versions uploaded to the
Kaggle dataset `ci-code` on 2026-12-04). Nothing below is changed after the results are seen; any later
analysis is reported as exploratory.

## Question
Does the MEG high-gamma (70-150 Hz) envelope carry object information during silent naming (4-6 s) that
held-out-block decoding can extract, when the low-frequency analyses of the paper did not?

## Primary test (one test)
- Window: silent naming, 4-6 s after picture onset. Seven participants.
- Decoding: nested leave-one-block-out; the candidate (bins, mean, tangent) is chosen by inner
  leave-one-block-out on the training blocks only.
- Group test: one-sided t-test of balanced accuracy against chance (1/6) over participants, alpha = 0.05.
  It is added to the paper's existing family of silent-naming tests and Holm-corrected with them.
- Supporting: number of participants with within-block permutation p < 0.05 (1000 permutations), and the
  information in bits per trial (bias-corrected, lower bound).

## Sanity conditions (the run is interpretable only if these hold)
- Picture window (0-2 s) above chance at group level (positive control).
- Baseline window (-0.5-0 s) at chance.

## A positive silent-naming result is attributed to silent naming only if all of these pass
- C1: baseline window at chance (as above).
- C2: a decoder trained on the picture window (0-2 s) and on the action window (2-4 s) does not transfer
  to the silent window above chance.
- C3: decoding survives with the frontal sensors nearest the eyes removed, and the high-gamma envelope of
  those sensors alone is at chance in the silent window.
- C4: a decoder trained on overt naming (6-8 s) does not transfer to the silent window; the silent window
  decoded from the articulation components alone is at chance.
- Planted-signal sensitivity is reported for the high-gamma features.

## Addendum (2026-12-04, before any result): battery of eleven mathematical fields
`code/math_battery.py` decodes the silent window (4-6 s; picture window 0-2 s as positive control) of the
1-40 Hz epochs with one decoder per field: point processes, time warping (label-free Woody alignment),
functional data analysis (B-spline coefficients), sampling theory (Nyquist-minimal Fourier
representation, cut-off chosen by inner leave-one-block-out), Wiener filtering (bias-corrected
object-signal spectrum), matched filtering (class templates searched over +-300 ms), Riemannian
tangent space, information geometry (minimum Jeffreys divergence to the Fisher-Rao class mean), optimal
transport (1-D Wasserstein quantile embedding of the envelope), Grassmannian geometry (projector embedding
of the trial subspace) and Lie-group invariants (time-shift-invariant Fourier magnitudes and relative
phases). Every fitted step uses training blocks only. Silent-window group p-values (one-sided t-test
against chance) are Holm-corrected across the eleven methods; the 100 ms bin LDA of the paper is run as
a reference and not counted. A survivor is then subject to C1-C4 as above before any attribution.
All eleven are first run on synthetic data with a planted, latency-jittered code to show that each
can detect a signal.

Revision on synthetic data only (no real data seen): three decoders failed the time-locked synthetic
code (19% against 64% for the reference) and were revised before the real run: functional data with
knots every 50 ms (was 16 basis functions), point process with signed crossings in 100 ms bins (was
envelope crossings in quarters), time warping as latent-onset classification with class-wise
alignment (was label-free alignment). After revision: 56%, 35% and 22%. Time warping stays weak at
single-trial signal-to-noise ratio and is run as specified, not tuned further.

Information probe (added 2026-12-04, before real results): `code/info_probe.py` scores each field's
transform alone with one fixed probe (shrinkage LDA, temperature fitted on training blocks) as bits on
held-out blocks, and the gain over the 100 ms bins. Synthetic self-test passed: every transform at 0 bits
without signal (-0.02 to 0), and each gains on the signal its mathematics targets (time-locked,
latency-jittered +-300 ms, power-only). Silent-window information per transform is tested against 0
over participants (one-sided t-test), Holm-corrected across the eleven transforms.

Discovery and replication (agreed 2026-12-04, before any real-data probe result):
1. Discovery: the eleven transforms are compared on the real MEG data (`info_probe.py`, Kaggle run
   ci-math-battery). The winner is the transform with the largest mean information gain over the
   reference in the silent window; ties or near-ties are broken by the picture window.
2. Freeze: the winner and all its settings are written into this file, with the date, before any other
   dataset is probed.
3. Replication: the frozen winner, unchanged, is applied to KaraOne (imagined 0-5 s), Chisco and FEIS
   imagined speech, and to all MEG windows. Success = information gain over the reference above 0 in the
   imagined window (one-sided test over participants, alpha 0.05 per dataset), followed by checks C1-C4.
   No other transform is run on these datasets until the replication result is recorded.
4. Synthetic data serve only to check implementations; no selection is made on them.

Discovery result and freeze (2026-12-04, 15:40, before any other dataset was probed):
MEG silent window, information probe, 7 participants (results/info_probe.csv): no transform carries
information above 0 (mean bits -0.257 to -0.0004; all Holm p = 1). By the rule above the winner is the
transform with the largest silent gain, sampling theory (Nyquist-minimal Fourier representation, cut-off
12 Hz): gain +0.0035 bits over the reference (p = 0.34, not significant). It is also the largest gain in
the picture window (+0.110 bits, p = 0.029 uncorrected, Holm 0.32; decoder 30.8% against 26.8% for the
reference, results/math_battery_summary.csv). Frozen: `sampling_theory` exactly as in
code/info_probe.py (fc = 12 Hz), compared with `reference_bins` by code/replicate_frozen.py. Information
geometry gave strongly negative bits in some participants (probe miscalibration on its distance
features), so its values are not interpretable as information.

Replication result (2026-12-04, KaraOne, 14 participants, run on the RTX 5080 machine,
F:\ci_probe\results\replicate_karaone.csv): the frozen transform did not replicate. Gain over the
reference: rest +0.111 bits (p = 0.093), prompt +0.033 (p = 0.16), imagined +0.009 (p = 0.15), overt
-0.310 (0/14 participants). Caveat: with about 15 trials per class and 5 blocks the probe is poorly
calibrated on KaraOne (reference -0.25 bits in rest; scikit-learn warned of single-trial classes in the
cross-fitting halves), so KaraOne bits are not reliable in absolute terms; the overt loss is consistent
with the overt information lying above the 12 Hz cut-off. Conclusion: no transform of the eleven yields
replicated information in silent or imagined speech, and the picture-window gain of sampling theory on MEG
does not generalise.

Discovery round 2 and final test (agreed with the user 2026-12-04, before any Chisco or FEIS probe):
- Discovery 2: all eleven transforms on Chisco (code/probe_windows.py; windows relative to reading onset:
  rest -1-0 s, reading 0-5 s, imagined 5-8.3 s; labels: 39 semantic categories, blocks = days). Winner =
  largest mean gain over the reference in the imagined window. Caveat known in advance: the 39 categories
  are at chance in the reading window in the paper, so Chisco has no working positive control with these
  labels.
- Freeze the Chisco winner here before FEIS is touched.
- Final test: FEIS (21 participants), never probed by any transform; the frozen winner(s) from MEG and
  from Chisco against the reference, imagined window, one-sided test over participants, alpha 0.05.
- The KaraOne all-transform sweep, if run, is exploratory only.
- Amendment (2026-12-04 16:25, after seeing 1 of 5 Chisco participants, before the rest): Chisco
  participant 1 shows about 0.015 bits for every transform in all three windows, including rest before
  reading, the known drift/label-order effect. The Chisco winner is therefore ranked by
  (imagined gain over reference) minus (rest gain over reference), i.e. task-specific gain, and
  information_geometry is excluded (probe miscalibration, strongly negative bits, as on MEG).

Chisco discovery result and freeze (2026-12-04, about 17:40; rest and imagined windows complete for all
5 participants, sub-05 reading still running; F:\ci_probe\results\probe_chisco.log): no task-specific
gain. Imagined gains over the reference of +0.01 to +0.02 bits (point process, Riemannian, Lie,
Grassmannian, optimal transport) are matched by the same gains in rest. Task-specific gain (imagined
minus rest): Wiener filter +0.0031 bits (p = 0.20, 2/5 participants), all others -0.020 to -0.001; Holm
p = 1 for all. Frozen by the rule: `wiener_filter` (code/info_probe.py), with sampling theory (MEG
winner), for the FEIS final test.

Efficiency on synthetic data (code/efficiency.py, results/efficiency_relative.csv; 3 signal types x 3
amplitudes, efficiency = bits / best of the 26 transforms): generalised eigenvectors 0.93 and
information geometry 0.90 overall; the 100 ms bin reference 0.17 (0.51 time-locked, 0 jittered, 0
power). The genie detector planned as yardstick was weaker than several transforms (no noise
whitening) and is not used.

Round 3, fields 16-30 (2026-12-04, before any real-data result): `code/info_probe2.py` adds fifteen
transforms (manifold geometry, topology, sheaf, generalised eigenvectors, random matrix theory, tensor CP,
compressed sensing, convex invariance, low rank, Procrustes, James-Stein shrinkage, Bayesian hierarchical,
latent EM, HMM, Gaussian process). Synthetic self-test: all at 0 bits without signal (-0.05 to +0.004);
each detects a planted signal; shrinkage, compressed sensing and low rank are weak at this SNR by
construction. Discovery on MEG (Kaggle run ci-math-16-30), same rule as round 1: winner = largest silent
gain over the reference, Holm across the fifteen. The winner is frozen here, then tested on KaraOne and
finally on FEIS with the other frozen winners.

Round 4, variants of all implementable fields (2026-12-04, about 18:15, before any round-4 result):
each of the 40 implemented transforms (code/info_probe.py, info_probe2.py, info_probe3.py) is run in
3-5 settings (about 150-200 variants), with settings fixed in code before the real run and each checked on
synthetic data for implementation only. Probe change, decided before results: PCA in the probe is computed
exactly (code/gpu_probe.py, PyTorch; identical to the scikit-learn probe to 1e-14 bits up to 200 features,
whereas scikit-learn switches to an approximate randomised PCA above about 500 features, which shifted
bits by up to 0.09). Discovery on MEG silent naming (4-6 s), 7 participants: ranked by mean gain over
reference_bins; the top 6 by gain are frozen here with all settings before any other dataset is probed.
Holm correction across all variants is reported, and the number of variants is stated with every result.
Replication: the frozen 6 on KaraOne imagined (0-5 s; rest -7 to -2 s as the drift control, task-specific
gain = imagined minus rest), then the final test on FEIS imagined, never probed before. Success on FEIS =
task-specific gain above 0, one-sided test over participants, Holm across the 6. Run on the RTX 2060 PC
on the CPU (12 threads); the profile showed the work is many small operations, for which the GPU is
slower than the CPU.

Round 4 discovery result and freeze (2026-12-04, about 20:10, before KaraOne or FEIS were probed with any
round-4 variant; results/round4_meg/round4_summary.csv): all 154 variants ran on 7 participants without
failure. Silent window: no variant carries information (best +0.0012 bits; reference -0.0036); best gains
+0.0048 bits (p = 0.30) and below; Holm p = 1 for all. Picture window (positive control): sampling theory
12 Hz +0.110 bits over the reference (7/7 participants, p = 0.029), sheaf +0.087 (7/7, p = 0.024); Holm
p = 1 across 154. Frozen by the rule (top 6 by silent gain), exactly as in code/info_probe4.py:
sampling_theory@fc30, matched_filter@shift150, recurrence@p30, recurrence@k8, sampling_theory (fc 12 Hz),
procrustes@bin50. Replication on KaraOne: rest -7 to -2 s, imagined 0-5 s; task-specific gain = imagined
gain minus rest gain, one-sided test over 14 participants, Holm across the 6. Mechanical fix decided now,
for FEIS (14 channels, fewer than K8 = 20 components): transforms that index K8 components use
min(K8, number of components); none of the frozen 6 is affected.

Round 4 replication results (2026-12-04, about 21:00; results/round4_karaone, results/round4_feis):
- KaraOne, 14 participants (rest -7 to -2 s, imagined 0-5 s, overt 5-7 s): no frozen variant replicates.
  Task-specific gain (imagined minus rest gain over the reference) -0.022 to -0.126 bits, p >= 0.87, Holm 1;
  every variant gains more in rest than in imagined. Positive control: reference 0.33 bits in overt speech.
  recurrence@p30 lost 3 folds to memory errors (12 parallel jobs); its mean uses the remaining folds.
- FEIS, 21 participants, never probed before (imagined 0-5 s, overt 5-10 s, rest 10-15 s, the only rest,
  after speech): no frozen variant replicates. Task-specific gain -0.016 to -0.064 bits, p >= 0.65, Holm 1.
  Imagined gains over the reference alone are large and "significant" (+0.06 to +0.12 bits, p < 0.01 for
  five of six), but equal or larger in rest and overt, and every transform is below 0 bits in every window,
  overt included: probe overconfidence with 16 classes and about 8 training trials per class, larger for
  the 400-feature reference. These gains are calibration differences, not information. The FEIS positive
  control fails, so FEIS alone cannot separate absence of information from an underpowered probe.
Conclusion of round 4: across 154 variants of 40 mathematical fields, no transform yields information about
the silently named or imagined item on MEG, and the top 6 do not replicate on KaraOne or FEIS. In the
picture window (MEG), low-pass Fourier (sampling theory) and the sheaf transform give 8-9 times the bits of
the 100 ms bin reference in 7/7 participants (not significant after correction across 154).

If the primary test fails the Holm correction, the result is reported as a null with its information
bound, in the same way as the other silent-naming analyses. Windows other than silent naming are
descriptive.

## Forward-model decoder, development on MEG and frozen transfer (written 2026-12-05, before any transfer run)

Development on MEG only (code/forward_decoder.py, code/layer_audit.py, code/forward_v4.py,
code/reactivation_scan.py; results/forward/). Model-based fault finding: a layer audit measured word
information after every stage. On the picture window the information sits in 0.2-0.4 s after onset and the
2 s window drowned it; rest-covariance whitening (+4 points) and a word-discriminative spatial projection
(+5) help. Silent naming: the raw input is already at chance (15.8%), no layer loses information.

Frozen model (FROZEN_V4), applied unchanged to any dataset:
- window onset..onset+2 s of the stimulus step, per-trial linear detrend, anti-aliased decimation to 50 Hz;
- whitening with the Ledoit-Wolf covariance of the dataset's rest window (MEG: separate rest recordings;
  KaraOne: rest -7 to -2 s of the same trials; FEIS: rest 10-15 s of the same trials);
- spatial projection to k = 16 word-discriminative components of the whitened class-mean time courses,
  fitted in the training fold;
- shrinkage LDA (lsqr, Ledoit-Wolf) on the 0.2-0.4 s slice after onset (the base study's 200-400 ms window,
  fixed in advance by that study);
- leave-one-block-out, accuracy against the existing benchmark models on the same windows and splits
  (results/bench/).
The k = 16 choice was made on MEG development blocks, so the MEG number (48.1% against the base SVM's
37.4%, all 10 blocks, 6/7 participants ahead, Wilcoxon p = 0.047) is optimistic. MEG locked blocks 9-10
were looked at three times during development and are not a clean test.

Transfer tests, run once each with FROZEN_V4: KaraOne prompt step (onset -2 s, 11 prompts, chance 9.1%) and
FEIS stimulus step (onset -6 s, 16 phonemes, chance 6.25%). One-sided test against chance over
participants, and paired comparison with the best benchmark model on the same window. These are stimulus
windows (seen and heard), the analogue of the MEG picture step, not imagined speech.

Silent-naming hypotheses tested on MEG during development (all null): H1a picture code reactivated at an
unknown time (shift-invariant decoder, onset marginalised by log-sum-exp): 16.6%; H1b overt-speech code
reactivated: 16.9%. Pre-picture negative control at chance. Next: H3, pooling across participants.

Transfer results (2026-12-05, FROZEN_V4, one run each; results/forward/transfer_*.csv):
- KaraOne prompt step: 18.6% (chance 9.1%), 13/14 participants above chance, p = 3.7e-5. Second of 45
  benchmark models on the same window and split; the best, xDAWN + tangent space, 19.6%, is not different
  (paired Wilcoxon p = 0.63, ours ahead in 6/14). Ahead of every deep network benchmarked (best CTNet 14.2%).
- FEIS stimulus step: 6.1% (chance 6.25%), p = 0.65. Every benchmark model is also at chance on this window
  (best ATCNet 6.3%), so FEIS stimulus carries no decodable item information for any model tested.

H3, pooling across participants (2026-12-05, code/pooled_hyperalign.py, results/forward/pooled_hyperalign.csv):
participants mapped to a shared 24-dimensional space by generalized Procrustes on picture-step word templates
(0-0.6 s; silent labels never used for the alignment; target alignment from its training blocks only);
decoder trained on all other participants plus the target's training blocks, 100 ms bins, shrinkage LDA.
- Picture (positive control): within 35.7%, sensor pooling 32.5%, hyperaligned 32.7% (all 7/7). Pooling does
  not help here: the alignment loses some person-specific information.
- Silent: within 15.6%, sensor pooling 17.0%, hyperaligned 17.4% (4/7 above chance, p = 0.19). Hyperaligned
  beats within in 6/7 (p = 0.031) only because within is below chance; neither is above chance.
H3 is not supported at this scale: seven-fold more training trials do not make silent naming decodable.

FROZEN_V4 on imagined speech (2026-12-05, onset = start of the imagined step, results/forward/transfer_*.csv):
- KaraOne imagined: 9.7% (chance 9.1%), 7/14, p = 0.28; rest control 8.4%.
- FEIS imagined: 5.6% (chance 6.25%), p = 0.96; rest control 6.8%.
- Chisco (2 participants, about 6,700 trials each, 39 semantic categories, balanced accuracy, chance 2.56%):
  imagined 2.2%; the reading step (positive control) is also at chance (2.4%), so the model carries no
  sentence-category information on Chisco at all and this test cannot speak to imagined speech.
No inner-speech dataset available locally yields item information with the frozen model.

FROZEN_V5 (written 2026-12-05 before the all-task runs; code/forward_v5.py). Bug fix found by fault
analysis: the slice reliability used held-out log-probabilities, which shrinkage LDA makes badly
overconfident, so every slice scored below chance and the combiner silently fell back to equal weights.
Reliability is now held-out accuracy above chance. The model keeps the 3 slices with the highest inner
leave-one-block-out accuracy on the training blocks, weighted by accuracy above chance. On MEG picture
(development): 49.2% on blocks 1-8, 43.9% on locked blocks 9-10, against 47.5% / 41.2% for the
hand-set 0.2-0.4 s slice. Frozen from here. Run once on every task of every dataset with the benchmark
windows (onset to onset + 2 s, leave-one-block-out over all blocks), balanced accuracy, compared with the
benchmark models of results/bench/.

FROZEN_V5 results (2026-12-05; results/forward/v5_*.csv; balanced accuracy, leave-one-block-out over all
blocks, benchmark windows). Reference = best existing decoder on all participants (results/bench/ and
AlignEEG, results/aligneeg_*.csv):
- MEG picture 49.1% (7/7, p = 0.001) vs AlignEEG 48.0%; MEG action 20.5% vs 19.9%; MEG overt 26.5% vs
  xDAWN + tangent space 32.9% (behind); MEG silent 18.4% (6/7, p = 0.015) vs best earlier silent decoder 19.1%.
- KaraOne prompt 20.0% (12/14) vs AlignEEG 19.8%; KaraOne overt 25.1% vs AlignEEG 28.0% (behind);
  KaraOne imagined 9.0% (chance 9.1%), rest 8.5%.
- FEIS stimulus 7.1% (p = 0.04) vs 6.3%; FEIS overt 6.2% (chance); FEIS imagined 7.0% (p = 0.03) but rest
  10-12 s also 7.0% and rest 12-14 s 6.5%: not specific to imagined speech.
A whole-window 100 ms-bin candidate added to the slice pool (FV4_FULL) did not improve development
accuracy enough (MEG overt 27.5% -> 28.1%, picture locked 43.9% -> 42.4%) and is not adopted.

Checks after the all-task runs (2026-12-05): previous-word carry-over for FROZEN_V5 (code/forward_v5_carryover.py,
first trial of each block dropped): MEG silent current word 17.4% (4/7, p = 0.21), previous word 14.2% (0/7);
MEG action current 19.0% (6/7, p = 0.04), previous 16.9%. The silent 18.4% of the full run is fragile.
A high-frequency (30-95 Hz) log-power candidate added to the slice pool changed MEG overt development accuracy
from 27.2% to 27.5% and picture not at all; not adopted.
Correction: the silent-window band-power "drift" (split-half reliability 0.43 falling to 0.003 across blocks)
reported during development was measured while the envelopes were numerically broken (log of power below
the 1e-30 floor); after the fix both reliabilities are about 0. It is not evidence of drift.
Manuscript draft: paper_forward/main.tex (figures code/make_forward_figures.py, table code/make_forward_tables.py).

## FROZEN_V8 (frozen 2026-12-05 14:30, before any run on blocks 9-10 with v8, KaraOne or Nieto)

Model: code/v8.py, unchanged: experts x, xfb, xtw, xlag, fbts, e, q; log-linear pool with non-negative
ridge maximum-likelihood weights from grouped inner held-out blocks. No expert is removed.
Development (MEG overt, blocks 1-8, 7 participants): pool 35.7%, xDAWN + tangent space (x) 33.7%,
best other expert 32.0%. The gain is uneven (sub-1010 +17.8 points).
Tests, one run each, in this order: KaraOne overt (5.05-7.05 s), MEG overt (all blocks), Nieto
pronounced, Nieto inner. Primary comparison on each: pool minus xDAWN + tangent space, paired over
participants (two-sided Wilcoxon), and pool against the best benchmark model of that dataset.
MEG overt is not independent (development blocks are included); KaraOne and Nieto were not used to
build v8, although earlier model versions were evaluated on KaraOne.

Harness fix after freezing (2026-12-05 15:00, code/v8.py): the KaraOne run crashed before producing any
result because a nested training subset lacked a class. Absent classes now get a floor probability, and a
training set with a single block is split into contiguous halves for the evoked expert (needed for the 3
Nieto sessions). Experts, features and pooling are unchanged; with all classes and two or more blocks
present the computation is identical.
Two further mechanical fixes, same date, before any KaraOne or Nieto result: (i) inner trials whose class is
absent from their inner training set are left out of the pooling-weight fit; (ii) if xDAWN fails because
the channels are linearly dependent (Nieto), the data are first reduced to the numerical rank of the
training data.
Harness bug fix (2026-12-05, about 15:20): the class-padding patch could be applied on top of an earlier
patch inside a worker. Fixed to patch once. The three KaraOne participants finished with the faulty patch
(MM08, MM09, MM10; their scores were seen) are set aside in results/forward/v8/stale_karaone and all
KaraOne participants are rerun. MEG and Nieto have all classes in every training subset, so the patch has
no effect there.
The rerun writes to results/forward/v8_k2 (E: cannot move files); the karaone files left in results/forward/v8 are from the faulty patch and are not used.

## SOURCE_NIETO (written 2026-12-05, before any source-space run; code/forward_k_nieto_source.py)

Question: does restricting the EEG to speech-related cortex let frozen v8 decode Nieto inner speech?
Data: Nieto et al. 2022, inner and pronounced conditions, all participants, window 1.5-3.5 s from cue,
leave-one-session-out.
Fixed pipeline: standard BioSemi-128 positions on fsaverage; average reference; MNE forward model (ico-5,
three-layer BEM), fixed orientation; eLORETA (lambda2 = 1/9, no depth weighting) with a Ledoit-Wolf noise
covariance from the rest of the training sessions. ROIs (aparc, each hemisphere separately): parsopercularis
+ parstriangularis; precentral below z = 40 mm; superiortemporal; supramarginal. Per ROI and hemisphere the
first 3 principal components of the training trials (24 channels). Inverse and components are fitted per
outer fold on training sessions only; v8 is unchanged (its rest whitener gets the training-session rest).
Primary metric: balanced accuracy of the v8 pool against 25% chance. Primary test: one-sided Wilcoxon
signed-rank across participants (accuracy - 25% > 0), alpha 0.05, inner speech only.
Positive control: the identical pipeline on nieto_pronounced. If it is not above chance by the same test, a
null on inner speech is uninformative and is reported as such.
One run of each condition. No change of ROIs, components, inverse settings or window after any result has
been seen. Single experts are descriptive. The result is reported whether positive or null; a positive result
needs the rest-window and muscle/ocular controls before it is read as inner speech.
