#!/usr/bin/env bash
# Decoder benchmark, scope A (docs/benchmark_plan.md). Two GPU lanes (more streams fill the GPU memory and
# slow every job): KaraOne in one, MEG in the other. Results in results/bench/<tag>*.csv (one file per
# participant group); reruns skip finished (model, participant) pairs. Then a single-stream pass that
# retries models that ran out of memory, AlignEEG on Chisco and the classical baselines, one at a time.
#   bash code/run_benchmark.sh
export PYTHONPATH=code
K=G:/ci_data/karaone_deriv/karaone
KG=(sub-MM05,sub-MM08,sub-MM09,sub-MM10,sub-MM11 sub-MM12,sub-MM14,sub-MM15,sub-MM16,sub-MM18 sub-MM19,sub-MM20,sub-MM21,sub-P02)
MG=(sub-1002,sub-1003,sub-1004,sub-1005 sub-1006,sub-1008,sub-1010)
out() { [ "$2" = 0 ] && echo "results/bench/$1.csv" || echo "results/bench/$1_$2.csv"; }

clean() {  # rows that failed for lack of memory are not results
  python - <<'PY'
import glob, pandas as pd
for f in glob.glob("results/bench/*.csv"):
    d = pd.read_csv(f)
    if "reason" in d:
        d[~d["reason"].fillna("").str.contains("MemoryError|out of memory|paging file|CUBLAS_STATUS|AcceleratorError")].to_csv(f, index=False)
PY
}
kara() {  # tag onset
  for i in 0 1 2; do
    for m in task foundation; do
      python code/benchmark_run.py $K --onset $2 --full 0,2 --tag $1 --eeg --models $m --subs ${KG[$i]} --out $(out $1 $i)
    done
  done
}
meg() {
  for i in 0 1; do
    python code/benchmark_run.py derivatives/epochs --onset $2 --full 0,2 --tag $1 --models task --subs ${MG[$i]} --out $(out $1 $i)
  done
}
laneA() { kara karaone_overt 5.05; kara karaone_prompt -2; }
laneB() { meg meg_overt 6; meg meg_picture 0; }

clean
laneA >> results/logs/bench_karaone.txt 2>&1 &
laneB >> results/logs/bench_meg.txt 2>&1 &
wait
echo LANES_DONE
clean
{ laneA; laneB; } >> results/logs/bench_retry.txt 2>&1
echo RETRY_DONE
python code/aligneeg.py G:/ci_data/chisco_deriv/chisco --onset 0 --full 0,5 --tag chisco_length --labels length \
  --out results/aligneeg_chisco_length.csv --jobs 2 > results/logs/aligneeg_chisco.txt 2>&1
echo CHISCO_DONE
bash code/run_benchmark_classical.sh
echo BENCH_ALL_DONE
