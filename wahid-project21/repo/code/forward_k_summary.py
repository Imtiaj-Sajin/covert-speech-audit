"""Consistency view of a protocol CSV (participant, model, [condition], seed, protocol, balanced_acc).

    python repo/code/forward_k_summary.py CSV [chance]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

df = pd.read_csv(sys.argv[1])
chance = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
if "condition" not in df:
    df["condition"] = "task"
per = df.groupby(["condition", "model", "protocol", "participant"]).balanced_acc.mean() * 100


def line(label, d):
    d = d.to_numpy()
    h = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = wilcoxon(d, alternative="greater").pvalue
    print(f"  {label:22s} mean {d.mean():+6.2f} [95% CI {d.mean() - h:+.2f}, {d.mean() + h:+.2f}]  "
          f"ahead {(d > 0).sum()}/{len(d)}  one-sided Wilcoxon p = {p:.3g}")


for (cond, model), g in per.groupby(["condition", "model"]):
    w = g.droplevel([0, 1]).unstack(0)
    print(f"{cond} {model}: n={len(w)} " + "  ".join(f"{k} {v:.2f}" for k, v in w.mean().items()))
    for k in w:
        line(f"{k} minus chance", w[k] - 100 * chance)
    for a, b in (("P1", "P2"), ("P2", "P3"), ("P1", "P3")):
        line(f"{a} minus {b}", w[a] - w[b])
