# after visualized foundation: the 5 deep models, seed 1, inner then visualized (raw BioSemi names, --eeg)
export PYTHONUTF8=1
until grep -q "FMVIS_DONE" $1; do sleep 120; done
vis=$(dirname "$(find data_nieto_vis -name 'sub-01.npz' | head -1)")
mkdir -p results_bundle/bench/nieto_seed1/preds
cat > results_bundle/bench/nieto_seed1/README.txt <<'R'
Seed 1 of the 2060's nieto_{t}_deeplocal command, run with code/benchmark_run_seed.py (copy of benchmark_run.py;
only change: torch.manual_seed and RandomState take --seed). Model initialisation is not separately seeded, as in
seed 0. Raw BioSemi names with --eeg, as seed 0: the channels named A1 and A2 are matched to the ear positions.
Run on an RTX 3060 Ti (seed 0 ran on the 2060).
R
cd repo
for t in inner visualized; do
  src=../data_nieto/$t; [ $t = visualized ] && src=../$vis
  for pass in 1 2; do ../.venv/Scripts/python -u -W ignore code/benchmark_run_seed.py $src --seed 1 --onset 1.5 --full 0,2 --tag nieto_${t}_s1 --eeg --models EEGNet,ShallowFBCSPNet,Deep4Net,EEGConformer,ATCNet --out results/bench/nieto_${t}_deep_s1.csv >> results/logs/k_nieto_seed1_$t.log 2>&1; echo "STEP seed1_${t}_pass$pass exit $?"; done
  ../.venv/Scripts/python -c "
import pandas as pd
d=pd.read_csv('results/bench/nieto_${t}_deep_s1.csv'); print(d.groupby(['model','status']).size().to_dict()); print((100*d[d.status=='ok'].groupby('model').balanced_acc.mean()).round(2).to_dict())"
  cp results/bench/nieto_${t}_deep_s1.csv results/logs/k_nieto_seed1_$t.log code/benchmark_run_seed.py ../results_bundle/bench/nieto_seed1/; cp results/bench/preds/nieto_${t}_s1_*.npz ../results_bundle/bench/nieto_seed1/preds/
  cd ..; sh repo/code/forward_k_upload.sh "Nieto $t deep seed 1"; cd repo
done
echo SEED1_DONE
