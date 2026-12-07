"""Category decoding (two classes) suggested by the picture confusion matrix: codes 2-4 and 5-7
form two confusion clusters, i.e. the two semantic categories (food, tools; which is which is not
documented). Shrinkage LDA, leave-one-block-out, label permutations within blocks.

    python code/category_decoding.py derivatives/epochs results/category.csv
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

import folds
from decode_baselines import fold_features, lobo_predict

N_PERM = 200


def null(fl, y, block, seed):
    p = lobo_predict(fl, y, block, np.random.RandomState(seed))
    ok = p >= 0
    return balanced_accuracy_score(y[ok], p[ok])


rows = []
for path in sorted(Path(sys.argv[1]).glob("sub-*.npz")):
    d = folds.load(path)
    cat = (d["y"] >= 5).astype(int)
    for w in ("baseline", "picture", "action", "silent", "overt"):
        fl = fold_features(folds.window(d["X"], d["times"], w), d["block"])
        p = lobo_predict(fl, cat, d["block"])
        ok = p >= 0
        ba = balanced_accuracy_score(cat[ok], p[ok])
        nulls = Parallel(n_jobs=16)(delayed(null)(fl, cat, d["block"], s) for s in range(N_PERM))
        pv = (1 + np.sum(np.array(nulls) >= ba)) / (1 + N_PERM)
        rows.append(dict(participant=path.stem, window=w, balanced_acc=ba, p=pv))
        print(f"{path.stem} {w:8s} BA={ba:.3f} p={pv:.3f}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(sys.argv[2], index=False)
print(df.groupby("window").agg(mean=("balanced_acc", "mean"),
                               sig=("p", lambda x: int((x < 0.05).sum()))).round(3))
