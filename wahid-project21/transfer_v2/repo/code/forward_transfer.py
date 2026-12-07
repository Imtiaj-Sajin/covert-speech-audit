"""Frozen forward-model decoder (FROZEN_V4, docs/infomax_plan.md) applied unchanged to another dataset.

window onset..onset+2 s -> detrend, decimate 50 Hz -> whiten with the rest-window covariance ->
k = 16 word-discriminative spatial components (training fold) -> shrinkage LDA on 0.2-0.4 s after onset.
Leave-one-block-out.

Usage:
    python -W ignore code/forward_transfer.py EPOCHS OUT.csv --onset -2 --rest -7:-2
    python -W ignore code/forward_transfer.py MEG_EPOCHS OUT.csv --onset 0 --rest separate
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import forward_decoder as fd
import forward_v4 as v4

K = 16
SLICE = (0.2, 0.4)
SPAN = 2.0


def run(path, onset, rest):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    X = X.astype(np.float32) if X.dtype == np.float16 else X
    fs = 1 / np.median(np.diff(times))
    S = fd.wave(X, times, onset, onset + SPAN, 0.0)
    if rest == "separate":
        rt = np.arange(d["rest"].shape[-1]) / fs
        R = fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)
    else:
        r0, r1 = (float(v) for v in rest.split(":"))
        R = fd.wave(X, times, r0, r1, 0.0)
    S = np.einsum("ij,njt->nit", fd.whitener(R), S)
    a, b = (int(round(t * fd.FS_OUT)) for t in SLICE)
    hits = 0
    pred = np.empty_like(y)
    for bk in np.unique(block):
        tr, te = block != bk, block == bk
        P = v4.project(S[tr], y[tr], min(K, S.shape[1]))
        Z = np.einsum("kc,nct->nkt", P, S)[..., a:b]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(Z[tr].reshape(tr.sum(), -1), y[tr])
        pred[te] = lda.predict(Z[te].reshape(te.sum(), -1))
        hits += (pred[te] == y[te]).sum()
    from sklearn.metrics import balanced_accuracy_score
    row = dict(participant=Path(path).stem, acc=hits / len(y), bacc=balanced_accuracy_score(y, pred),
               chance=1 / len(np.unique(y)), n=len(y))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--onset", type=float, required=True)
    ap.add_argument("--rest", required=True)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, a.onset, a.rest) for f in files))
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    p = ttest_1samp(df.acc - df.chance, 0, alternative="greater").pvalue
    pb = ttest_1samp(df.bacc - df.chance, 0, alternative="greater").pvalue if len(df) > 2 else np.nan
    print(f"balanced {100 * df.bacc.mean():.2f}% (p = {pb:.3g}) | per participant {list((100 * df.bacc).round(2))}")
    print(f"mean {100 * df.acc.mean():.1f}%  chance {100 * df.chance.mean():.1f}%  "
          f"above {(df.acc > df.chance).sum()}/{len(df)}  p = {p:.4g}")


if __name__ == "__main__":
    main()
