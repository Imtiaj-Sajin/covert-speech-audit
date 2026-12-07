#!/bin/sh
# Full decoder runs (EEGNet encoder, leave-one-block-out, 5 seeds): ablations on silent naming
# plus positive controls on picture and overt naming.
set -e
S="--seeds 0 1 2 3 4"
T="python -u code/train_tcn.py derivatives/epochs"
export PYTHONPATH=code OMP_NUM_THREADS=4
# done: $T $S --window picture --no-artic --out results/dec_picture.csv
# done: $T $S --window overt   --no-artic --out results/dec_overt.csv
# done: $T $S --no-artic --out results/dec_sil_plain.csv
# done: $T $S --out results/dec_sil_artic.csv
# done: $T $S --no-artic --lam-run 0.3 --lam-tau 0.3 --out results/dec_sil_adv.csv
$T $S --no-artic --lam-carry 0.3    --out results/dec_sil_carry.csv
$T $S --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 --out results/dec_sil_full.csv
echo ALL_DONE
