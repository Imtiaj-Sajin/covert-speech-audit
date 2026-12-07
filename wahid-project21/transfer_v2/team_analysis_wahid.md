# Team analysis, 3060 Ti PC, 2026-12-05

Balanced accuracy in %. "above" = participants above chance. p = one-sided Wilcoxon, uncorrected unless said.
CLOSED means the question the check asked is answered well enough to act on; it is not proof of absence.

## 1. Ledger of controls

| Check | Result (chance) | Verdict | What would change it |
|---|---|---|---|
| KaraOne imagined 0:2, v8 | 15.03 (9.09), 12/14, p=.0019 | OPEN as a decoding claim | superseded by the rows below |
| late 3:5 | 14.23, 13/14, p=.0003 | CLOSED: not only prompt-offset residue | - |
| mid 2:4 | 12.34, 11/14, p=.004 | context only | - |
| classical, 0:2 | FB-TS 15.64, MDM 14.66, xDAWN+TS 14.59, TS 14.31 | CLOSED: v8 has no lead here | - |
| rest -7:-5, v8 | 10.73, 8/14, p=.076; imagined minus rest +4.3 (p=.010) at 0:2, +3.5 (p=.025) late, +1.6 (p=.12) mid | OPEN: rest not clearly at chance | more rest windows; held-out-session data |
| within phonemes 0:5, v8 | 14.64 (14.29), 8/14, p=.43; pre-prompt rest 11.95; paired +2.7, p=.13 | CLOSED: no evidence of decoding within phonemes | more trials per class |
| within words 0:5, v8 | crashed in evoked expert (cause not verified); v8 not patched | no v8 result | declared harness fix or the 2060 versions |
| within words 0:5, 8 classical (25) | MDM 31.34 (p=.020, Holm .16), TS 29.25, FB-TS 28.00, others 24.8-27.3 | OPEN (underpowered, 48-60 trials) | more word trials |
| words pre-prompt rest, 8 classical | all at chance; imagined minus rest MDM +5.5 (p=.025), FB-TS +5.7 (p=.050), xDAWN+TS +5.6 (p=.11) | OPEN | same |
| MEG silent cut 4:5.5, v8 (16.67) | 17.30, 4/7, p=.29; no-q 17.97, p=.15; x-stack 16.93 | CLOSED for the 19.61 claim: does not survive | a causal-filtered 4:6 run (shorter window also loses signal) |
| MEG rest -0.5:0 | 15.76, 2/7; no-q 16.51; only fbts above (18.52, p=.039, 1 of 7) | CLOSED: rest at chance | - |
| q-expert leak (v6.band_covs filters the whole epoch, then cuts) | found by reading code. Re-pool without q: imagined 0:2 15.19 vs 15.03, late 14.17 vs 14.23, mid 12.50 vs 12.34 | pool: CLOSED as small on KaraOne. Size of the leak inside q itself: OPEN | rerun q with cut-then-filter |
| KaraOne prompt (positive control) | v8 20.18, no-q 20.18, x-stack 18.73, x 19.58 | not a confound check | paired test against baselines |

Data layout: phoneme trials are stored before word trials and each section has blocks 1-5. The 11-class
leave-one-block-out therefore has both sections in train and test, so a section offset is learnable.

## 2. Deep expert (ShallowFBCSPNet) vs v8, KaraOne overt, dev MM05-MM12
Same folds and trials as v8 (asserted). Means: x 34.41, v8 pool 33.68, xtw 32.37, xlag 30.31, q 22.21,
deep 22.04, e 21.72, fbts 18.70, xfb 16.52. Hybrid 8-expert pool 33.28 (7-expert re-pool 33.68, identical to v8).
Correct/incorrect correlation deep vs v8 pool 0.20 (x vs xtw, for reference, 0.62).
Deep right and v8 wrong: 10.0% of trials. v8 right and deep wrong: 21.6%.
Reading: errors are weakly correlated, but the pool gains nothing. Weak correlation is not enough when the
new expert is much weaker; with about 105 inner trials the pool weights also cannot learn which trials to
trust it on (my interpretation, not tested). Expected hybrid gain on this dataset: none. MEG dev: still running or see out_deep.
Also note: on these six, v8's pool (33.68) is below its own x expert (34.41).

## 3. What we should have done differently (blunt)
1. Controls first. Rest-window, within-section and window-only filtering should have been the harness before
   any model was compared. Most of today's positive covert results had to be re-opened afterwards.
2. Filtering. Cut, then filter, everywhere, with a test that changes data outside the window and asserts
   the features do not change.
3. Too many variants on the same few participants (154 transforms, then versions up to v8/v9). Development
   and confirmation sets should have been fixed before the first model.
4. The goal "beat every baseline on every task" pushed toward pooling the baselines and toward claims the
   data do not carry (imagined 0:2: FB-TS ahead; overt dev: x ahead of the pool).
5. Reproducibility: results must be files in the repo from the start; deep GPU training here is not
   bit-repeatable (same script, same data: 59.2 and 60.2 on one participant).
6. For covert speech the limit looks like the data (few trials, one session or blocks, section order), not
   the model.
