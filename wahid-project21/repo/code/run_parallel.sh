#!/bin/sh
# Run one train_tcn.py configuration with every participant as a separate process (all on the GPU
# at once), then merge the per-participant CSVs and prediction files into the usual names.
#   sh code/run_parallel.sh <epochs dir> <out csv> <train_tcn args...>
export PYTHONPATH=code OMP_NUM_THREADS=2
E=$1; OUT=$2; shift 2
STEM=${OUT%.csv}
mkdir -p results/logs results/_parts
for f in "$E"/sub-*.npz; do
  s=$(basename "$f" .npz); s=${s#sub-}
  python -u code/train_tcn.py "$E" --subjects "$s" "$@" --out "results/_parts/$(basename "$STEM")_$s.csv" \
    > "results/logs/$(basename "$STEM")_$s.log" 2>&1 &
done
wait
python - "$STEM" <<'PY'
import sys, glob, os, shutil
import pandas as pd
stem = sys.argv[1]; base = os.path.basename(stem)
parts = sorted(glob.glob(f"results/_parts/{base}_*.csv"))
parts = [p for p in parts if not p.endswith("_pred.npy")]
pd.concat([pd.read_csv(p) for p in parts]).to_csv(stem + ".csv", index=False)
for p in parts:
    s = p[len(f"results/_parts/{base}_"):-4]
    for f in glob.glob(f"results/_parts/{base}_{s}_sub-*_pred.npy"):
        shutil.move(f, f"{stem}_{os.path.basename(f)[len(base) + len(s) + 2:]}")
    os.remove(p)
print("merged", stem + ".csv", len(parts), "participants")
PY
