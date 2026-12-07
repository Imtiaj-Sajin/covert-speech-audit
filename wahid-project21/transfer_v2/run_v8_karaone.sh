#!/bin/sh
# Frozen v8 on KaraOne prompt then imagined; finished participants are skipped on rerun.
cd "$(dirname "$0")/v8"
export JOBLIB_TEMP_FOLDER=F:/codes/wahid-project21/transfer_v2/joblib_tmp PYTHONUTF8=1
PY=../../.venv/Scripts/python
for t in "karaone_prompt -2:0" "karaone_imagined 0:2"; do
  set -- $t
  $PY -u -W ignore v8.py ../../data/karaone ../out_v8 $1 --window=$2 --rest=-7:-2 --jobs 6 > ../logs/$1.log 2>&1
  echo "$1 exit $?"; tail -15 ../logs/$1.log
done
