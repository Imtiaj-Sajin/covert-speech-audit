#!/bin/sh
# External validation: classical baseline and the confound-invariant decoder on Nieto EEG and MegNIST
export PYTHONPATH=code OMP_NUM_THREADS=4
L="python -u code/decode_baselines.py"
T="python -u code/train_tcn.py"
S="--seeds 0 1 2 3 4"
# --- Nieto inner-speech EEG (articulation from the pronounced condition, carryover from the cue)
python -u code/prepare_external.py nieto G:/ci_data/nieto_ds003626/derivatives derivatives/nieto
$L derivatives/nieto --perm 200 --out results/ext_nieto_lda.csv
$T derivatives/nieto $S --no-artic --probe --save-ckpt G:/ci_data/checkpoints/ext_nieto_plain --out results/ext_nieto_plain.csv
$T derivatives/nieto $S --save-ckpt G:/ci_data/checkpoints/ext_nieto_artic --out results/ext_nieto_artic.csv
$T derivatives/nieto $S --no-artic --lam-run 0.3 --lam-tau 0.3 --probe --save-ckpt G:/ci_data/checkpoints/ext_nieto_adv --out results/ext_nieto_adv.csv
$T derivatives/nieto $S --no-artic --lam-carry 0.3 --save-ckpt G:/ci_data/checkpoints/ext_nieto_carry --out results/ext_nieto_carry.csv
$T derivatives/nieto $S --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 --save-ckpt G:/ci_data/checkpoints/ext_nieto_full --out results/ext_nieto_full.csv
# --- MegNIST imagined digits (leave-one-day-out; no separate cue or overt epochs)
python -u code/prepare_external.py megnist G:/ci_data/megnist derivatives/megnist
$L derivatives/megnist --perm 200 --out results/ext_megnist_lda.csv
$T derivatives/megnist $S --no-artic --probe --save-ckpt G:/ci_data/checkpoints/ext_megnist_plain --out results/ext_megnist_plain.csv
$T derivatives/megnist $S --no-artic --lam-run 0.3 --lam-tau 0.3 --probe --save-ckpt G:/ci_data/checkpoints/ext_megnist_adv --out results/ext_megnist_adv.csv
echo ALL_DONE
