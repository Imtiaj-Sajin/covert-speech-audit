"""Final test of v11 (docs/v11_plan.md, "Final test"): wrapper only. For each participant of one converted dataset:
  1. v8.run (frozen code/v8.py, unchanged) -> v8 npz with inner and test log-probabilities
  2. the 8 baselines of code/benchmark_classical.py, each with its own `fold` function, on the same blocks
  3. v11.run (frozen code/v11.py, unchanged; CHOSEN = a_pool), reading the v8 npz of step 1
Nothing in the decoders, pooling or selection is changed: TASKS of v11 gets one entry for this dataset (folder,
window, rest, v8 folder), as the Kaggle runners of v10 did for v9sl.TASKS.

    python v11_final_run.py NAME EPOCHS_DIR OUT_DIR --window t0:t1 --rest separate|t0:t1 [--only sub-..]
"""
import argparse
import glob
import os
import sys
import time
import traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import benchmark_classical as bc
import folds
import v8
import v11

V8DIR = "v8final"


def baselines(path, t0, t1):
    d = folds.load(Path(path))
    y = (d["y"] - d["y"].min()).astype(np.int64)
    rel = d["times"] - t0
    X = d["X"][..., (rel >= -1e-9) & (rel < t1 - t0 - 1e-9)].astype(np.float32)   # the window v8 and v11 use
    sf = 1.0 / np.median(np.diff(d["times"]))
    preds, acc = {}, {}
    for name in bc.MODELS:
        try:
            pred = np.full(len(y), -1)
            for b in np.unique(d["block"]):
                te, pr = bc.fold(name, X, y, d["block"], b, sf)
                pred[te] = pr
            ok = pred >= 0
            preds[name] = pred
            acc[name] = balanced_accuracy_score(y[ok], pred[ok])
        except Exception as e:  # noqa: BLE001  (as benchmark_classical: recorded as not applicable)
            print("baseline not applicable:", Path(path).stem, name, type(e).__name__, str(e)[:150], flush=True)
            acc[name] = np.nan
    return preds, acc


def one(name, path, out, t0, t1, rest):
    P = Path(path).stem
    row = dict(dataset=name, participant=P)
    v8out = Path(out) / V8DIR
    try:
        t = time.time()
        v8.run(str(path), t0, t1, rest, str(v8out), name, 10**9)
        row["sec_v8"] = round(time.time() - t)
        t = time.time()
        preds, acc = baselines(path, t0, t1)
        np.savez(Path(out) / f"baselines_{name}_{P}.npz", **{k: v for k, v in preds.items()})
        row.update({f"b:{k}": v for k, v in acc.items()})
        row["sec_base"] = round(time.time() - t)
        t = time.time()
        v11.run(name, P, str(Path(out) / "v11"), None, str(Path(out)), True)
        z = np.load(Path(out) / "v11" / f"{name}_{P}.npz")
        s = z["scored"]
        for k in ["v11", "v8"] + [f for f in z.files if f.startswith("out_") or f.startswith("test_")]:
            row[k.replace("out_", "").replace("test_", "e:")] = balanced_accuracy_score(z["y"][s], z[k][s].argmax(1))
        row["sec_v11"] = round(time.time() - t)
        row["status"] = "ok"
    except Exception as e:  # noqa: BLE001  reported as failed, never rerun with changed settings
        row["status"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        traceback.print_exc()
    print("ROW", {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame([row]).to_csv(Path(out) / f"row_{name}_{P}.csv", index=False)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    out = Path(a.out)
    (out / V8DIR).mkdir(parents=True, exist_ok=True)
    (out / "v11").mkdir(parents=True, exist_ok=True)
    if not (out / "v8_scoreboard.csv").exists():
        pd.DataFrame(columns=["task", "participant", "best_baseline"]).to_csv(out / "v8_scoreboard.csv", index=False)
    v11.TASKS[a.name] = (a.epochs, (t0, t1), a.rest, V8DIR)
    files = sorted(glob.glob(os.path.join(a.epochs, "sub-*.npz")))
    if a.only:
        files = [f for f in files if Path(f).stem in a.only]
    rows = [one(a.name, f, out, t0, t1, a.rest) for f in files]
    tag = a.name + ("_" + a.only[0] if a.only else "")
    pd.DataFrame(rows).to_csv(out / f"rows_{tag}.csv", index=False)
    print("FINAL_DONE", tag, flush=True)


if __name__ == "__main__":
    main()
