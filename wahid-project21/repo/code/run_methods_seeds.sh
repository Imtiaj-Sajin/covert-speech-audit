#!/bin/sh
# Seeds 1-4 for the methods screened with seed 0 only (results/m_*_s1-4.csv)
export PYTHONPATH=code OMP_NUM_THREADS=4
T="python -u code/train_tcn.py derivatives/epochs --no-artic --seeds 1 2 3 4"
for a in shallow atcnet deep4 conformer; do $T --arch $a --out results/m_${a}_s1-4.csv; done
$T --train-windows picture action silent overt --out results/m_multistep_all_s1-4.csv
$T --train-windows silent overt --out results/m_multistep_overt_s1-4.csv
$T --train-windows picture silent --out results/m_multistep_picture_s1-4.csv
python -u code/train_brainmagick.py derivatives/epochs data/zenodo_15789569/raw --window silent --seeds 0 1 2 3 4 --out results/bm_silent_5seeds.csv
echo ALL_DONE
