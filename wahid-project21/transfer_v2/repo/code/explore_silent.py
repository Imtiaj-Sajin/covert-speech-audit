"""Screen feature types for the silent-naming window (leave-one-block-out, single trial).

Screening only: choosing the best of several feature sets on the same data inflates accuracy, so
the winner must be confirmed with nested selection and permutations before it is reported.

Feature sets:
  evoked      100 ms bins over the 2 s window, shrinkage LDA (baseline)
  evoked_1s   100 ms bins over the first second only
  pseudo      evoked, but training on pseudo-trials (means of 3 same-object training trials)
  tangent     broadband covariance in Riemannian tangent space, logistic regression
  fb_tangent  filter-bank (theta, alpha, beta, gamma) tangent space, logistic regression
  bandpower   log power per channel and band, shrinkage LDA

Usage:
    python code/explore_silent.py derivatives/epochs --out results/explore_silent.csv
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.filter import filter_data
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folds

SFREQ = 200.0
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))


def pseudo_trials(X, y, rng, k=3):
    """Average k same-object trials (training data only)."""
    Xp, yp = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i in range(0, len(idx) - k + 1):
            pick = idx[rng.choice(len(idx), k, replace=False)]
            Xp.append(X[pick].mean(0))
            yp.append(c)
    return np.array(Xp), np.array(yp)


def tangent_features(Xtr, Xte):
    cov = Covariances("oas")
    ts = TangentSpace(metric="riemann")
    Ctr, Cte = cov.fit_transform(Xtr.astype(np.float64)), cov.transform(Xte.astype(np.float64))
    return ts.fit_transform(Ctr), ts.transform(Cte)


def band(X, lo, hi):
    return filter_data(X.astype(np.float64), SFREQ, lo, hi, verbose=False)


def run_participant(path):
    d = folds.load(path)
    y, block, times = d["y"], d["block"], d["times"]
    # band-pass on the full epoch, then cut the silent window, to avoid edge effects
    full_bands = {b: band(d["X"], *f) for b, f in BANDS.items()}
    preds = {k: np.full(len(y), -1) for k in
             ["evoked", "evoked_1s", "pseudo", "tangent", "fb_tangent", "bandpower"]}
    rng = np.random.RandomState(0)
    for b in np.unique(block):
        tr, te = block != b, block == b
        Xw = folds.window(d["X"], times, "silent")
        prep = folds.FoldPrep().fit(Xw[tr])
        Xtr, ktr = prep.transform(Xw[tr])
        Xte, kte = prep.transform(Xw[te])
        Xtr, ytr, Xte = Xtr[ktr], y[tr][ktr], Xte[kte]
        te_idx = np.flatnonzero(te)[kte]

        def put(name, p):
            preds[name][te_idx] = p

        F = lambda X, s=slice(None): folds.bin_time(X[..., s], SFREQ).reshape(len(X), -1)
        put("evoked", lda().fit(F(Xtr), ytr).predict(F(Xte)))
        first = slice(0, int(SFREQ))
        put("evoked_1s", lda().fit(F(Xtr, first), ytr).predict(F(Xte, first)))
        Xp, yp = pseudo_trials(Xtr, ytr, rng)
        put("pseudo", lda().fit(F(Xp), yp).predict(F(Xte)))

        Ttr, Tte = tangent_features(Xtr, Xte)
        put("tangent", logreg().fit(Ttr, ytr).predict(Tte))

        fb_tr, fb_te, bp_tr, bp_te = [], [], [], []
        for name in BANDS:
            Bw = folds.window(full_bands[name], times, "silent")[:, prep.good]
            Btr = ((Bw[tr] - prep.center) / prep.scale)[ktr]
            Bte = ((Bw[te] - prep.center) / prep.scale)[kte]
            a, c = tangent_features(Btr, Bte)
            fb_tr.append(a)
            fb_te.append(c)
            bp_tr.append(np.log(Btr.var(-1)))
            bp_te.append(np.log(Bte.var(-1)))
        put("fb_tangent", logreg().fit(np.hstack(fb_tr), ytr).predict(np.hstack(fb_te)))
        put("bandpower", lda().fit(np.hstack(bp_tr), ytr).predict(np.hstack(bp_te)))

    pdir = Path("results/preds")
    pdir.mkdir(parents=True, exist_ok=True)
    for name, p in preds.items():
        np.save(pdir / f"{name}_silent_{path.stem}.npy", p)
    out = []
    for name, p in preds.items():
        ok = p >= 0
        out.append(dict(participant=path.stem, features=name,
                        balanced_acc=balanced_accuracy_score(y[ok], p[ok])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/explore_silent.csv"))
    args = parser.parse_args()
    rows = Parallel(n_jobs=7)(delayed(run_participant)(p)
                              for p in sorted(args.epochs.glob("sub-*.npz")))
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(args.out, index=False)
    table = df.pivot(index="participant", columns="features", values="balanced_acc")
    print(table.round(3).to_string())
    print("mean:", table.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
