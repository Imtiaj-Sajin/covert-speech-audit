# waits for the fetch to finish, then runs the 14 decode units, 3 at a time (one unit = one row x one participant)
export PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /f/ci3060_ds8809
until [ -f epochs/ds008809_audio_post/sub-07.npz ] && [ -f epochs/ds008809_audio_imagery/sub-07.npz ] && ! pgrep -f v11_final_fetch5 >/dev/null 2>&1 && ! tasklist 2>/dev/null | grep -q NOTHING; do
  if grep -q "Traceback" fetch.log; then echo FETCH_TRACEBACK; exit 1; fi; sleep 60; done
P=/f/codes/wahid-project21/.venv/Scripts/python
unit() { row=$1; n=$2
  [ -f out/ds008809_audio_$row/row_ds008809_audio_${row}_sub-0$n.csv ] && return
  if [ $row = imagery ]; then W=0:1.5; else W=0:5; fi
  $P -u -W ignore code/v11_final_run.py ds008809_audio_$row epochs/ds008809_audio_$row out/ds008809_audio_$row --window=$W --rest=separate --only sub-0$n > logs/${row}_sub-0$n.log 2>&1
  echo "UNIT_DONE $row sub-0$n exit $?"; }
export -f unit; export P
for n in 1 2 3 4 5 6 7; do echo "imagery $n"; echo "post $n"; done | xargs -P 3 -L 1 sh -c 'bash -c "unit $0 $1"'
echo ALL_UNITS_DONE
