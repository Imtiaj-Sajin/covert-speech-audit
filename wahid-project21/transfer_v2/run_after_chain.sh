#!/bin/sh
# Starts when the running chain (within-section, MEG silent cut) has finished.
cd "$(dirname "$0")"
export JOBLIB_TEMP_FOLDER=F:/codes/wahid-project21/transfer_v2/joblib_tmp PYTHONUTF8=1
until grep -q "STEP meg_silent_cut" "$1"; do sleep 60; done
(cd v8 && ../../.venv/Scripts/python -u -W ignore forward_k_section_rest.py ../../data/karaone ../section_rest_data ../out_v8 ../logs)
../.venv/Scripts/python -u -W ignore v8/v8.py ../data/meg_epochs out_v8 meg_silent_restctl --window=-0.5:0 --rest=separate --jobs 6 > logs/meg_silent_restctl.log 2>&1; echo "STEP meg_silent_restctl exit $?"; sed -n '/^chance/,$p' logs/meg_silent_restctl.log
