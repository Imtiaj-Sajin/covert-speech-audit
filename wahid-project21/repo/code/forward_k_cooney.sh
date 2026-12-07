# Claim 3 (Cooney 2020), master's script unchanged: grid by participant groups (2 processes), then final, then upload
export PYTHONUTF8=1
S=data_coretto_c3/repro_cooney2020.py; O=repo/results/repro/cooney2020_detail; mkdir -p $O
G1="1 5 9 13"; G2="2 6 10 14"; G3="3 7 11 15"; G4="4 8 12"
step() { stage=$1; k=$2; shift 2; eval subs=\$G$k; .venv/Scripts/python -u -W ignore $S --data data_coretto_c3 --stage $stage --out $O/${stage}_k$k.csv "$@" --subjects $subs >> $O/${stage}_k$k.log 2>&1; echo "STEP ${stage}_k$k exit $?"; }
join() { .venv/Scripts/python -c "import pandas as pd,glob,sys; f=sorted(glob.glob('$O/$1_k*.csv')); d=pd.concat(map(pd.read_csv,f)); d.to_csv('$O/$1.csv',index=False); print('$1',len(d),'rows',d.participant.nunique(),'participants'); sys.exit(0 if d.participant.nunique()==15 and len(d)==$2 else 1)"; }
up() { mkdir -p results_bundle/repro/cooney2020_detail; cp $O/* results_bundle/repro/cooney2020_detail/; cp data_coretto_c3/repro_cooney2020.py results_bundle/code/; sh repo/code/forward_k_upload.sh "$1"; }
step grid 1 & step grid 2 & wait; step grid 3 & step grid 4 & wait
join grid 3840 || { echo "GRID INCOMPLETE"; exit 1; }
up "Cooney 2020 grid"
step final 1 --grid $O/grid.csv & step final 2 --grid $O/grid.csv & wait; step final 3 --grid $O/grid.csv & step final 4 --grid $O/grid.csv & wait
join final 120 || { echo "FINAL INCOMPLETE"; exit 1; }
grep -h -A7 "inter selection" $O/final_k1.log | head -8
.venv/Scripts/python -c "
import pandas as pd
d=pd.read_csv('$O/final.csv'); m=100*d.groupby('participant')[['R','P1','P2','P3']].mean()
print(m.mean().round(2).to_string()); print('sd over participants',m.std().round(2).to_dict()); print('above 20:',(m>20).sum().to_dict())
"
up "Cooney 2020 final"; echo COONEY_DONE
