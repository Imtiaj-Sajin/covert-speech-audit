# after inner seeds 1-2: upload, then pronounced seed 2 only (seeds 0 and 1 was run on Kaggle by the master)
T=$1
until grep -q "STEP nieto_inner_seeds12" $T; do sleep 300; done
sh repo/code/forward_k_upload.sh "Nieto inner seeds 0-2"
cd repo
../.venv/Scripts/python -u -W ignore code/forward_k_nieto_dl.py ../data_nieto/pronounced results/forward/k_nieto_dl_pronounced.csv 2 >> results/logs/k_nieto_dl_pronounced.log 2>&1; echo "STEP nieto_pronounced_seed2 exit $?"
../.venv/Scripts/python code/forward_k_summary.py results/forward/k_nieto_dl_pronounced.csv | tee results/logs/k_nieto_dl_pronounced_summary_seed2.txt
cd ..; sh repo/code/forward_k_upload.sh "Nieto pronounced seed 2"; echo NIETO_QUEUE_DONE
