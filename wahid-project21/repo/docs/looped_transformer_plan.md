# Pretrained, aligned looped transformer on Chisco: design fixed before any result

Written 2026-11-25, after a from-scratch pilot (code/looped_transformer.py: 20.5% on the MEG picture
step against 48.0% for AlignEEG; 15.2% on KaraOne overt speech against 26.6%) and before any run of the
design below.

## Data and task
Chisco, five participants, sentence length in tertiles (short, medium, long; balanced accuracy, chance
33.3%; code/chisco_length.py), reading window 0-5 s at 100 Hz, all EEG channels of the prepared files.
Held-out unit: recording day. Baselines on the same days: time-locked shrinkage LDA (40.4%) and AlignEEG.

## Model
Looped transformer: 50 ms patches embedded by a linear layer across channels, learned positions, one
transformer encoder layer (width 128, 4 heads, feed-forward 256, dropout 0.1, pre-norm) applied 8 times
with shared weights and the input added at every loop; mean over patches, linear read-out.

## Preprocessing (fitted without the held-out day)
Per participant: robust scaling and Euclidean alignment fitted on the training days (pooled.prepare),
then one global scale.

## Training
1. Self-supervised pretraining, one model per held-out day index: masked-patch reconstruction (40% of
   patches masked, mean-squared error on the masked patches) on all trials of all five participants
   except that participant's held-out day; 15 epochs.
2. Fine-tuning per participant and held-out day: the pretrained network plus read-out, cross-entropy
   with label smoothing 0.1, AdamW, augmentation (circular time shift of up to 50 ms, 10% channel
   dropout, Gaussian noise at 0.1 of the signal scale), early stopping on the last training day
   (patience 8 epochs, at most 60 epochs).
3. One seed (0). No other configuration is run; nothing is tuned on the held-out days.

## Report
Per-participant balanced accuracy on the held-out days, against LDA and AlignEEG with paired one-sided
Wilcoxon tests, whatever the outcome.

## Amendment, 2026-11-25 12:32, before any fine-tuned or held-out score existed
The masked-reconstruction loss fell only from 193.4 to about 190.5 in 15 epochs (held-out day 1), so
reconstruction of raw patches gives the model little to learn. A second configuration is added, run in
addition to the first (both are reported):
1. Supervised pretraining across participants: the same looped transformer, with one linear input layer
   per participant (channels x channels, initialised to the identity), trained with cross-entropy on the
   labelled trials of all five participants except each participant's held-out day and last training day
   (early stopping on the pooled last training days, patience 5, at most 30 epochs); then fine-tuning per
   participant as in the original design.
2. Ensemble with the baseline: class probabilities of the fine-tuned transformer and of time-locked
   shrinkage LDA (100 ms bins over 0-5 s, robust scaling fitted on the training days) are averaged with
   weight w for the transformer, w in {0, 0.25, 0.5, 0.75, 1}, chosen on the last training day.
Reported: transformer alone and ensemble, per participant, against LDA and AlignEEG.

## Second amendment, 2026-11-25: LDA-anchored looped transformer (written before its first run)
Idea: the looped transformer starts from the aligned shrinkage-LDA decoder and learns a correction.
Logits = LDA logits (aligned, 100 ms bins over the whole window, fitted on the training trials and frozen)
+ g * transformer logits, with g a learned scalar initialised at 0, so the model equals aligned LDA at
the start of training and departs from it only as far as the training trials support. Each loop of the
shared layer refines the representation; the read-out is a correction to the LDA answer.
Development on Chisco (cross-participant supervised pretraining and per-participant fine-tuning as in the
first amendment). The configuration that results is then fixed and applied unchanged to the MEG picture
step and KaraOne overt speech, which are not used for its development, against AlignEEG on the same
held-out blocks.
