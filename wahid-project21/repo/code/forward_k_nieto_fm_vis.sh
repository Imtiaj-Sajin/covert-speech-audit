# visualized: wait for the inner/pronounced foundation job, download, map, run, upload
export PYTHONUTF8=1
until grep -q "FM_DONE" $1; do sleep 120; done
mkdir -p data_nieto_vis && .venv/Scripts/python -m kaggle datasets download mdwahiduzzamansuva/ci-nieto-visualized -p data_nieto_vis --unzip -q > /dev/null 2>&1; echo "download $?"
src=$(dirname "$(find data_nieto_vis -name 'sub-01.npz' | head -1)"); echo "source $src, files $(ls $src/sub-*.npz | wc -l)"
cd repo
../.venv/Scripts/python code/forward_k_nieto_map.py ../$src ../data_nieto_fm/visualized || exit 1
for pass in 1 2; do ../.venv/Scripts/python -u -W ignore code/benchmark_run.py ../data_nieto_fm/visualized --onset 1.5 --full 0,2 --tag nieto_visualized_foundation --models Labram,CBraMod --eeg >> results/logs/k_nieto_fm_visualized.log 2>&1; echo "STEP fm_visualized_pass$pass exit $?"; done
../.venv/Scripts/python -c "
import pandas as pd; from scipy.stats import t,wilcoxon
d=pd.read_csv('results/bench/nieto_visualized_foundation.csv'); print(d.groupby(['model','status']).size().to_dict())
for m,g in d[d.status=='ok'].groupby('model'):
    x=100*g.balanced_acc-25; h=t.ppf(.975,len(x)-1)*x.std()/len(x)**.5
    print(m,'mean %.2f | minus chance %+.2f [%.2f, %.2f] | above %d/%d | p=%.3g'%(x.mean()+25,x.mean(),x.mean()-h,x.mean()+h,(x>0).sum(),len(x),wilcoxon(x,alternative='greater').pvalue))
"
cd ..; mkdir -p results_bundle/bench/nieto_fm/preds; cp repo/results/bench/nieto_visualized_foundation.csv repo/results/logs/k_nieto_fm_visualized.log results_bundle/bench/nieto_fm/; cp repo/results/bench/preds/nieto_visualized_foundation_*.npz results_bundle/bench/nieto_fm/preds/; sh repo/code/forward_k_upload.sh "Nieto visualized foundation models"; echo FMVIS_DONE
