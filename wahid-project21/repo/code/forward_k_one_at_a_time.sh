# ONE GPU job at a time: seed-1 task bench, then pronounced seed 2, then inner seed 2
export PYTHONUTF8=1
until grep -q "SEED1_DONE" $1; do sleep 120; done
cd repo
for t in pronounced inner; do
  ../.venv/Scripts/python -u -W ignore code/forward_k_nieto_dl.py ../data_nieto/$t results/forward/k_nieto_dl_$t.csv 2 >> results/logs/k_nieto_dl_$t.log 2>&1; echo "STEP nieto_${t}_seed2 exit $?"
  ../.venv/Scripts/python code/forward_k_summary.py results/forward/k_nieto_dl_$t.csv | tee results/logs/k_nieto_dl_${t}_summary_seed2.txt
  cd ..; sh repo/code/forward_k_upload.sh "Nieto $t seed 2"; cd repo
done
echo NIETO_SEED2_DONE
