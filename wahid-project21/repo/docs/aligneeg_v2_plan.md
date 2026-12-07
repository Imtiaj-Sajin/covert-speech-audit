# AlignEEG v2: design fixed before any v2 result

Written 2026-11-23, before AlignEEG v2 was run on any data. Committed to the repository so that the
design can be checked against its date.

## Why a second version
AlignEEG v1 (code/upgrade_nested.py) chose among nine candidates that all use windows between 0.05 and
1.0 s after the onset of the decoded window. Out of sample it raised decoding in MEG and KaraOne but
gave lower accuracy than whole-window shrinkage LDA for the Nieto arrow cue (mostly explained by the
one-second windows: one-second LDA gave 26.6% against AlignEEG 25.6%) and for Nieto pronounced words
(one-second LDA 35.5% against AlignEEG 27.9%). v2 addresses both causes with two changes, fixed here.

## The design
1. **Candidates**: the nine v1 candidates, unchanged, plus two whole-window candidates:
   - `lda_bin100_full_aligned`: shrinkage LDA on 100 ms bin means over the whole condition window,
     after Euclidean alignment (as the v1 candidates).
   - `lda_bin100_full_plain`: the same without alignment, i.e. the time-locked shrinkage LDA baseline
     of the paper (robust scaling, bad channels and rejection fitted on training data). This is the
     fallback: when it is best inside the training blocks, v2 uses it.
2. **Whole-window definition**: the window used by the baseline LDA for that condition in the paper
   (given on the command line as `--full start,end` in seconds relative to the decoded-window onset).
3. **Selection**: unchanged, leave-one-block-out inside the training blocks, refit of the chosen
   candidate on all training blocks, one score on the held-out block.
4. **Nothing else changes**: preprocessing, folds, metric (balanced accuracy), statistics (paired
   one-sided Wilcoxon against the baseline, per-participant permutation tests).

## How v2 is evaluated
- **Primary, out of sample**: datasets not used by this project before this document was written
  (candidates under consideration: 3M-CPSEED, OpenNeuro ds006465; overt/covert picture naming with
  tripolar electrodes, OpenNeuro ds008895), on their positive-control conditions (overt speech,
  mouthed speech, picture onset), against the same whole-window shrinkage LDA baseline. The datasets,
  conditions and windows are fixed after reading each dataset's documentation and before any decoding.
- **Secondary, post hoc**: all conditions already analysed in the paper. These are reported as post hoc
  because the v2 changes were motivated by the Nieto results.
- v1 is reported unchanged alongside, as originally specified.
