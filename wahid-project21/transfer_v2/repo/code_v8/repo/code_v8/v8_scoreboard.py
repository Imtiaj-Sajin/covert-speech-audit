"""results/forward/v8_scoreboard.csv: per task and participant, full v8, the pool without e and q (stack),
and the best baseline that was run on all participants of the task. Only finished tasks are included."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba

from v7_dev import pool_weights
from v8 import NAMES

R = Path(__file__).resolve().parents[1] / "results"
DIRS = [R / "forward/v8", R / "forward/v8_k2", R / "forward/v8_rest"]
BASE = NAMES[:5]


def baselines(task, parts):
    files = [*R.glob(f"bench/{task}.csv"), *R.glob(f"bench/{task}_*.csv"), *R.glob(f"aligneeg_{task}.csv")]
    B = pd.concat([pd.read_csv(f) for f in files])
    acc = B["balanced_acc"] if "balanced_acc" in B else B["bacc"]
    if "bacc" in B:
        acc = acc.fillna(B["bacc"])
    B["acc"] = acc
    B["model"] = B["model"].fillna("AlignEEG") if "model" in B else "AlignEEG"
    if "status" in B:
        B = B[B.status.fillna("ok") == "ok"]
    t = B.pivot_table(index="participant", columns="model", values="acc").reindex(parts)
    full = t.loc[:, t.count() == len(parts)]
    return full, [m for m in t.columns if m not in full.columns]


def stack_acc(f):
    d = np.load(f)
    y, s = d["y"], d["scored"]
    pred = np.full(len(y), -1)
    for key in [k for k in d.files if k.startswith("te_")]:
        b = key[3:]
        tr, te = d[f"tr_{b}"], d[key]
        inner = np.stack([d[f"inner_{k}_{b}"].astype(float) for k in BASE])
        yt = y[tr]
        # as in v8.py: trials whose class the inner models never saw carry the floor value; leave them out
        seen = inner[:, np.arange(len(yt)), yt].max(0) > np.log(1e-11)
        a = pool_weights(inner[:, seen], yt[seen])
        pred[te] = np.tensordot(a, np.stack([d[f"test_{k}"][te] for k in BASE]), 1).argmax(1)
    return ba(y[s], pred[s]), ba(y[s], d["pool"][s].argmax(1))


rows, notes = [], []
for D in DIRS:
    for csv in sorted(D.glob("*.csv")):
        task = csv.stem
        if task.startswith("dev_"):
            continue
        parts = pd.read_csv(csv).participant.tolist()
        B, incomplete = baselines(task, parts)
        best = B.mean().idxmax()
        for p in parts:
            stack, full = stack_acc(D / f"{task}_{p}.npz")
            rows.append(dict(task=task, participant=p, full=full, stack=stack,
                             best_baseline_name=best, best_baseline=B.loc[p, best]))
        if incomplete:
            notes.append(f"{task}: {len(incomplete)} models not run on all participants")

df = pd.DataFrame(rows)
df.to_csv(R / "forward/v8_scoreboard.csv", index=False)
print((100 * df.groupby("task")[["full", "stack", "best_baseline"]].mean()).round(2))
print(df.groupby("task").best_baseline_name.first())
print("\n".join(notes))
