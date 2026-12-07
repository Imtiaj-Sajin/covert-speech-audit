#!/bin/sh
# Internal validation of the confound-invariant decoder (silent naming, leave-one-block-out)
export PYTHONPATH=code OMP_NUM_THREADS=4
T="python -u code/train_tcn.py derivatives/epochs"
# linear probes: block/position information left in the embedding, without and with adversaries
$T --seeds 0 1 2 3 4 --no-artic --probe --out results/val_probe_plain.csv
$T --seeds 0 1 2 3 4 --no-artic --lam-run 0.3 --lam-tau 0.3 --probe --out results/val_probe_adv.csv
# ablation: unconditional carryover penalty
$T --seeds 0 1 2 3 4 --no-artic --lam-carry 0.3 --carry-uncond --out results/val_carry_uncond.csv
# nested selection of the loss weight (grid 0, 0.1, 0.3, 1) for the full model
$T --seeds 0 1 2 --lam-run 1 --lam-tau 1 --lam-carry 1 --nested --probe --out results/val_full_nested.csv
# final proposed model (all components) with fold checkpoints for release
$T --seeds 0 1 2 3 4 --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 --save-ckpt G:/ci_data/checkpoints/meg_full --out results/final_full.csv
$T --seeds 0 1 2 3 4 --no-artic --save-ckpt G:/ci_data/checkpoints/meg_plain --out results/final_plain.csv
# category (food vs tool clusters) decoding, 200 permutations
python -u code/category_decoding.py derivatives/epochs results/category.csv
echo ALL_DONE
