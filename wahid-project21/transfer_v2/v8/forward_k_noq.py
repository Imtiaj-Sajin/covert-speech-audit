"""Re-pool saved v8 log-probabilities with a subset of experts (same pool_weights as v8).
    python forward_k_noq.py OUTDIR TAG        (run from the v8 folder)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score
from v7_dev import pool_weights
from v8 import NAMES

SETS = {"full": NAMES, "no_q": [k for k in NAMES if k != "q"], "stack_x": ["x", "xfb", "xtw", "xlag", "fbts"]}
res = {s: [] for s in SETS}
for f in sorted(Path(sys.argv[1]).glob(f"{sys.argv[2]}_sub-*.npz")):
    d = np.load(f)
    y, block, sc, C = d["y"], d["block"], d["scored"], d["pool"].shape[1]
    for s, names in SETS.items():
        pool = np.zeros_like(d["pool"])
        for b in [int(k[3:]) for k in d.files if k.startswith("tr_")]:
            tr, te = d[f"tr_{b}"], d[f"te_{b}"]
            seen, ub = np.zeros(len(y), bool), np.unique(block[tr])   # v8's rule: class must be in inner training
            for grp in np.array_split(ub, min(4, len(ub))):
                ite, itr = tr & np.isin(block, grp), tr & ~np.isin(block, grp)
                seen[ite] = np.isin(y[ite], y[itr])
            L = np.stack([d[f"inner_{k}_{b}"] for k in names]).astype(np.float64)[:, seen[tr]]
            a = pool_weights(L, y[tr & seen])
            pool[te] = np.tensordot(a, np.stack([d[f"test_{k}"][te] for k in names]), 1)
        if s == "full":
            print(f.stem, "full pool predictions differing from v8:", int((pool[sc].argmax(1) != d["pool"][sc].argmax(1)).sum()))
        res[s].append(balanced_accuracy_score(y[sc], pool[sc].argmax(1)))
chance = 1 / C
for s, v in res.items():
    v = np.array(v)
    print(f"{s:8s} mean {100*v.mean():.2f} chance {100*chance:.2f} above {(v > chance + 1e-9).sum()}/{len(v)} "
          f"p={wilcoxon(v - chance, alternative='greater').pvalue:.3g} | " + " ".join(f"{100*x:.2f}" for x in v))
