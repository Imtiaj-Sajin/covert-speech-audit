# Where do deep decoders gain? Analysis fixed before the benchmark is complete

Written 2026-11-26. At this point the benchmark had finished one or two participants per model for
MEG overt naming and KaraOne; no model had been run with the manipulations below.

## Question
In conditions where braindecode networks exceed AlignEEG in the completed benchmark, is the advantage
carried by activity that the framework attributes to muscle (overt articulation) rather than to neural
responses?

## Conditions and models
Every scope-A condition in which at least one network's group mean exceeds AlignEEG. Models: the three
networks with the highest group mean in that condition, and AlignEEG. Same folds, preprocessing and
training recipe as the benchmark (docs/benchmark_plan.md).

## Manipulations (each applied to training and test data, fitted on nothing)
1. Low-pass at 15 Hz (zero-phase FIR), removing the band in which surface muscle activity dominates
   while keeping evoked responses.
2. Lateral sensors removed. MEG: the 25% of sensors with the largest absolute left-right coordinate.
   EEG: FT7, FT8, T7, T8, TP7, TP8, FT9, FT10, TP9, TP10, F7, F8 where present.

## Test
For each manipulation and network: the change in (network minus AlignEEG) from the original to the
manipulated data, per participant; one-sided Wilcoxon that the network's advantage shrinks. Holm over
networks and manipulations within each condition. Reported whatever the outcome, with the group means.

## Interpretation fixed in advance
- Advantage shrinks under both manipulations: the networks' gain is attributed to lateral, high-frequency
  activity consistent with muscle, and the text says so.
- Advantage persists: the networks decode information AlignEEG misses there, and the text says so.
