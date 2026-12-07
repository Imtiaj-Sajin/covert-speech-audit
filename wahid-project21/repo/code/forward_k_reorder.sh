# master's order: inner seed 1, then pronounced seed 2, then inner seed 2
export PYTHONUTF8=1
until grep -q "SEED_DONE 1" repo/results/logs/k_nieto_dl_inner.log; do sleep 30; done
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -like 'python*' -and \$_.CommandLine -match 'k_nieto_dl_inner.csv 1,2' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo "stopped inner 1,2 after seed 1; the queued pronounced seed 2 starts now"
until grep -q "NIETO_QUEUE_DONE" $1; do sleep 300; done
cd repo
../.venv/Scripts/python -u -W ignore code/forward_k_nieto_dl.py ../data_nieto/inner results/forward/k_nieto_dl_inner.csv 2 >> results/logs/k_nieto_dl_inner.log 2>&1; echo "STEP nieto_inner_seed2 exit $?"
../.venv/Scripts/python code/forward_k_summary.py results/forward/k_nieto_dl_inner.csv | tee results/logs/k_nieto_dl_inner_summary_3seeds.txt
cd ..; sh repo/code/forward_k_upload.sh "Nieto inner seeds 0-2 complete"; echo INNER_SEED2_DONE
