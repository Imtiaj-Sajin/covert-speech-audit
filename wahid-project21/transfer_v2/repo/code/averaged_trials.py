"""Single-trial vs block-averaged decoding (shrinkage LDA, leave-one-block-out).

In each held-out block, the test trials of each object (about five) are averaged before
prediction, as in the base study. Writes results/avg_trials.csv.

    python code/averaged_trials.py derivatives/epochs results/avg_trials.csv
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

rows = []
for path in sorted(Path(sys.argv[1]).glob("sub-*.npz")):
    d = folds.load(path)
    y, block = d["y"], d["block"]
    for w in ("picture", "action", "silent", "overt"):
        Xw = folds.window(d["X"], d["times"], w)
        ys, ps, yt, pt = [], [], [], []
        for b in np.unique(block):
            tr, te = block != b, block == b
            prep = folds.FoldPrep().fit(Xw[tr])
            Xtr, ktr = prep.transform(Xw[tr])
            Xte, kte = prep.transform(Xw[te])
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                folds.bin_time(Xtr[ktr], 200.0).reshape(ktr.sum(), -1), y[tr][ktr])
            F = folds.bin_time(Xte[kte], 200.0).reshape(kte.sum(), -1)
            ye = y[te][kte]
            ys.append(ye); ps.append(clf.predict(F))
            for c in np.unique(ye):
                yt.append(c); pt.append(clf.predict(F[ye == c].mean(0, keepdims=True))[0])
        rows.append(dict(participant=path.stem, window=w,
                         single=balanced_accuracy_score(np.concatenate(ys), np.concatenate(ps)),
                         averaged=balanced_accuracy_score(yt, pt)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
