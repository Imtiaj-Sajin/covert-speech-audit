#!/bin/sh
# MEG-native backbone (docs/preregistration.md, Section 10). Stage 1 selects the size on the
# picture positive control; set SIZE accordingly, then run stage 2.
export PYTHONPATH=code OMP_NUM_THREADS=4
T="python -u code/train_tcn.py"
OPT="--arch megconformer --lr 1e-4 --wd 5e-2"
SMALL="--mc-layers 2 --mc-dim 64 --mc-heads 4"
BASE="--mc-layers 4 --mc-dim 144 --mc-heads 4"
STAGE=${1:-1}
SIZE=${SIZE:-$SMALL}

if [ "$STAGE" = 1 ]; then
  $T derivatives/epochs $OPT $SMALL --window picture --no-artic --seeds 0 1 2 --out results/mc_size_small_picture.csv
  $T derivatives/epochs $OPT $BASE  --window picture --no-artic --seeds 0 1 2 --out results/mc_size_base_picture.csv
  echo STAGE1_DONE; exit 0
fi

S="--seeds 0 1 2 3 4"
E=derivatives/epochs
$T $E $OPT $SIZE $S --window picture --no-artic --out results/mc_picture.csv
$T $E $OPT $SIZE $S --window overt --no-artic --out results/mc_overt.csv
$T $E $OPT $SIZE $S --no-artic --probe --out results/mc_sil_plain.csv
$T $E $OPT $SIZE $S --out results/mc_sil_artic.csv
$T $E $OPT $SIZE $S --no-artic --lam-run 0.3 --lam-tau 0.3 --probe --out results/mc_sil_adv.csv
$T $E $OPT $SIZE $S --no-artic --lam-carry 0.3 --out results/mc_sil_carry.csv
$T $E $OPT $SIZE $S --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 --save-ckpt G:/ci_data/checkpoints/mc_full --out results/mc_sil_full.csv
$T derivatives/nieto $OPT $SIZE $S --no-artic --probe --out results/ext_nieto_mc_plain.csv
$T derivatives/nieto $OPT $SIZE $S --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 --out results/ext_nieto_mc_full.csv
$T derivatives/megnist $OPT $SIZE $S --no-artic --probe --out results/ext_megnist_mc_plain.csv
echo ALL_DONE
