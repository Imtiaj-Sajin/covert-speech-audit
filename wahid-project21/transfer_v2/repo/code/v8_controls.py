"""Diagnostic on saved MEG development predictions (FROZEN_V8 unchanged): which experts carry the gain?
Pools are re-fitted with the same inner folds and the same pooling code."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from v7_dev import pool_weights
from v8 import NAMES

R = Path(__file__).resolve().parents[1] / "results/forward/v8"
BASE = ["x", "xfb", "xtw", "xlag", "fbts"]
SETS = {"x": ["x"], "stack": BASE, "stack+e": BASE + ["e"], "stack+q": BASE + ["q"], "full": NAMES,
        **{f"minus_{k}": [n for n in NAMES if n != k] for k in NAMES}}

rows, W = [], []
for f in sorted(R.glob("dev_meg_overt_sub-*.npz")):
    d = np.load(f)
    y, s = d["y"], d["scored"]
    row = dict(participant=f.stem[-8:])
    for name, ks in SETS.items():
        pred = np.full(len(y), -1)
        for key in [k for k in d.files if k.startswith("te_")]:
            b = key[3:]
            tr, te = d[f"tr_{b}"], d[key]
            if len(ks) == 1:
                z = d[f"test_{ks[0]}"][te]
            else:
                a = pool_weights(np.stack([d[f"inner_{k}_{b}"].astype(float) for k in ks]), y[tr])
                z = np.tensordot(a, np.stack([d[f"test_{k}"][te] for k in ks]), 1)
                if name == "full":
                    W.append(a)
            pred[te] = z.argmax(1)
        row[name] = 100 * balanced_accuracy_score(y[s], pred[s])
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(R.parent / "v8_controls_dev_meg_overt.csv", index=False)
print(df[["participant", "x", "stack", "stack+e", "stack+q", "full"]].round(1).to_string(index=False))
m = df.drop(columns="participant").mean()
print("\nmean", m[["x", "stack", "stack+e", "stack+q", "full"]].round(2).to_dict())
print("leave-one-out (full minus without):", {k: round(m["full"] - m[f"minus_{k}"], 2) for k in NAMES})
print("mean weights:", dict(zip(NAMES, np.mean(W, 0).round(3).tolist())))
