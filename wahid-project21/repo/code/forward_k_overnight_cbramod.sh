# CBraMod: mean-removal diagnostic, then seeds 0-3 (3407 already done) and the 5-seed table
run() { name=$1; shift; .venv/Scripts/python -u -W ignore repo/code/forward_k_cbramod.py data_bcic/raw/raw repo/results/forward/k_cbramod_bcic_$name.csv "$@" > repo/results/logs/k_cbramod_$name.log 2>&1; echo "STEP $name exit $?"; grep -E "^authors|^P[12]" repo/results/logs/k_cbramod_$name.log; }
run demean --diag-demean; sh repo/code/forward_k_upload.sh "CBraMod mean-removal diagnostic"
for s in 0 1 2 3; do run seed$s --seed=$s || true; sh repo/code/forward_k_upload.sh "CBraMod seed $s"; done
.venv/Scripts/python - <<'P'
import pandas as pd, pathlib
d = pathlib.Path("repo/results/repro")
t = pd.concat([pd.read_csv(d / ("cbramod.csv" if s == 3407 else f"cbramod_seed{s}.csv")).assign(seed=s)
               for s in (3407, 0, 1, 2, 3) if s == 3407 or (d / f"cbramod_seed{s}.csv").exists()])
t.to_csv(d / "cbramod_5seeds.csv", index=False)
q = t[t.participant == "pooled"].groupby("protocol").acc.agg(["mean", "std", "count"])
print(q.to_string())
P
sh repo/code/forward_k_upload.sh "CBraMod 5 seeds"; echo CBRAMOD_QUEUE_DONE
