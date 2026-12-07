#!/bin/sh
# Recent deep-learning methods on silent naming (1 seed screen, leave-one-block-out, all participants)
export PYTHONPATH=code OMP_NUM_THREADS=4
T="python -u code/train_tcn.py derivatives/epochs --no-artic --seeds 0"
for a in shallow conformer atcnet deep4; do $T --arch $a --out results/m_$a.csv; done
$T --train-windows picture action silent overt --out results/m_multistep_all.csv
$T --train-windows silent overt --out results/m_multistep_overt.csv
$T --train-windows picture silent --out results/m_multistep_picture.csv
echo ALL_DONE
