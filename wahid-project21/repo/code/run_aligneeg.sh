#!/usr/bin/env bash
# AlignEEG (with the whole-window candidates) on every condition of the paper; windows as the LDA baseline.
#   bash code/run_aligneeg.sh
set -e
export PYTHONPATH=code
K=G:/ci_data/karaone_deriv/karaone
C=G:/ci_data/chisco_deriv/chisco
run() { python code/aligneeg.py "$1" --onset "$2" --full "$3" --tag "$4" --out "results/aligneeg_$4.csv" --jobs 6 "${@:5}"; }
run derivatives/epochs 0 0,2 meg_picture
run derivatives/epochs 2 0,2 meg_action
run derivatives/epochs 4 0,2 meg_silent
run derivatives/epochs 6 0,2 meg_overt
run $K 5.05 0,2 karaone_overt
run $K -2 0,2 karaone_prompt
run $K 0 0,5 karaone_imagined
run derivatives/feis 5 0,5 feis_overt
run derivatives/feis 0 0,5 feis_imagined
run derivatives/nieto 1.5 0,2 nieto_inner
run derivatives/nieto 0.5 -0.5,1.0 nieto_cue
run derivatives/nieto_pronounced 1.0 0,2.5 nieto_pronounced
# Chisco is run separately (results/logs/aligneeg_chisco.txt):
# run $C 0 0,5 chisco_length --labels length
echo ALIGNEEG_ALL_DONE
