#!/bin/sh
# Imagined-speech controls, frozen v8 unchanged; finished participants are skipped on rerun.
cd "$(dirname "$0")/v8"
export JOBLIB_TEMP_FOLDER=F:/codes/wahid-project21/transfer_v2/joblib_tmp PYTHONUTF8=1
PY=../../.venv/Scripts/python
v8() { $PY -u -W ignore v8.py ../../data/karaone ../out_v8 $1 --window=$2 --rest=-7:-2 --jobs 6 > ../logs/$1.log 2>&1; echo "STEP $1 exit $?"; sed -n '/^chance/,$p' ../logs/$1.log; }
v8 karaone_imagined_late 3:5
v8 karaone_imagined_mid 2:4
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY -u -W ignore benchmark_classical.py ../../data/karaone --onset 0 --full 0,2 --tag karaone_imagined --jobs 6 > ../logs/classical_imagined.log 2>&1; echo "STEP classical exit $?"
v8 karaone_imagined_restctl -7:-5
