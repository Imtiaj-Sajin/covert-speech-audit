"""full v8 pool against the pool without e and q ("stack"), from saved predictions: python v8_stack.py DIR TAG"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score as ba

from v7_dev import pool_weights
from v8 import NAMES

BASE = NAMES[:5]
full, stack, x, q, W = [], [], [], [], []
for f in sorted(Path(sys.argv[1]).glob(f"{sys.argv[2]}_sub-*.npz")):
    d = np.load(f)
    y, s = d["y"], d["scored"]
    pred = np.full(len(y), -1)
    for key in [k for k in d.files if k.startswith("te_")]:
        b = key[3:]
        tr, te = d[f"tr_{b}"], d[key]
        a = pool_weights(np.stack([d[f"inner_{k}_{b}"].astype(float) for k in BASE]), y[tr])
        pred[te] = np.tensordot(a, np.stack([d[f"test_{k}"][te] for k in BASE]), 1).argmax(1)
    full.append(100 * ba(y[s], d["pool"][s].argmax(1)))
    stack.append(100 * ba(y[s], pred[s]))
    W.append(d["weights"].mean(0))
df = np.array(full) - stack
print(sys.argv[2], f"full {np.mean(full):.2f} stack {np.mean(stack):.2f} diff {df.mean():+.2f} ahead {(df > 0).sum()}/{len(df)} "
      f"p={wilcoxon(df).pvalue:.3g}; without largest {np.delete(df, df.argmax()).mean():+.2f}")
print("weights", dict(zip(NAMES, np.mean(W, 0).round(3).tolist())))
