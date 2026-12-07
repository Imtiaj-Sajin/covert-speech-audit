"""AlignEEG with two whole-window candidates (design note: docs/aligneeg_v2_plan.md).

v1 (code/upgrade_nested.py) chooses among nine aligned candidates that use 0.05-1.0 s after the onset of
the decoded window. v2 adds, unchanged in every other respect:
  lda_bin100_full_aligned  shrinkage LDA on 100 ms bin means over the whole condition window, after
                           robust scaling and Euclidean alignment fitted on the training trials
  lda_bin100_full_plain    the same without alignment: the time-locked shrinkage LDA baseline of the
                           paper, so that v2 can fall back to it when it is best inside the training blocks
The v1 candidates see only the first second (as in v1); the whole-window candidates see --full. The
choice is made by leave-one-block-out inside the training blocks; the held-out block is scored once.
Bin widths use the sampling rate of the data (Chisco is stored at 100 Hz).

    python code/aligneeg.py derivatives/epochs --onset 0 --full 0,2 --tag meg_picture --out results/aligneeg_meg_picture.csv
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds
from pooled import prepare
from upgrade_screen import VARIANTS, ensemble_predict

FULL = ["lda_bin100_full_aligned", "lda_bin100_full_plain"]
NAMES = list(VARIANTS) + FULL


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def features(X, times, t0, t1, width, sf):
    sel = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    W = X[..., sel]
    if width is None:
        return W.reshape(len(W), -1)
    n = max(1, int(round(width * sf)))
    k = W.shape[-1] // n
    return W[..., :k * n].reshape(*W.shape[:2], k, n).mean(-1).reshape(len(W), -1)


def plain(X, fit_mask):
    """Robust scaling, bad channels and rejection fitted on fit_mask, no alignment (the paper's LDA baseline)."""
    prep = folds.FoldPrep().fit(X[fit_mask])
    return prep.transform(X)


def prepared(X1, Xf, fit_mask):
    return {"v1": prepare(X1, fit_mask), "full_aligned": prepare(Xf, fit_mask), "full_plain": plain(Xf, fit_mask)}


def fit_predict(P, y, train, test, t1, tf, name, sf, full):
    if name in FULL:
        X, keep = P["full_aligned"] if name.endswith("aligned") else P["full_plain"]
        tr, te = train & keep, test & keep
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:  # e.g. every test trial rejected by the thresholds
            return te, np.array([], int)
        F = features(X, tf, full[0], full[1], 0.1, sf)
        return te, lda().fit(F[tr], y[tr]).predict(F[te])
    X, keep = P["v1"]
    tr, te = train & keep, test & keep
    if te.sum() == 0 or len(np.unique(y[tr])) < 2:
        return te, np.array([], int)
    t0_, t1_, width, clf = VARIANTS[name]
    F = features(X, t1, t0_, t1_, width, sf)
    if clf == "ensemble":
        return te, ensemble_predict(F[tr], y[tr], F[te], X.shape[1])
    return te, clf().fit(F[tr], y[tr]).predict(F[te])


def outer_fold(X1, Xf, y, block, b, t1, tf, sf, full):
    inner = {n: [] for n in NAMES}
    for c in [c for c in np.unique(block) if c != b]:
        fit_mask = (block != b) & (block != c)
        P = prepared(X1, Xf, fit_mask)
        for n in NAMES:
            te, pred = fit_predict(P, y, fit_mask, block == c, t1, tf, n, sf, full)
            if te.sum() >= 5:
                inner[n].append(balanced_accuracy_score(y[te], pred))
    scored = sorted([n for n in NAMES if inner[n]], key=lambda n: -np.mean(inner[n])) or NAMES[:1]
    P = prepared(X1, Xf, block != b)
    for best in scored:  # the best inner candidate that can score the held-out block
        te, pred = fit_predict(P, y, block != b, block == b, t1, tf, best, sf, full)
        if len(pred):
            return te, pred, best
    return te, pred, scored[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onset", type=float, required=True, help="onset of the decoded window (s)")
    ap.add_argument("--full", required=True, help="whole condition window, start,end in s relative to the onset")
    ap.add_argument("--labels", choices=["length"], help="length: Chisco sentence length in tertiles")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    full = tuple(float(v) for v in a.full.split(","))
    rows = []
    for p in sorted(a.epochs.glob("sub-*.npz")):
        d = folds.load(p)
        y = d["y"] - d["y"].min()
        if a.labels == "length":
            from searchlight import length_labels
            y = length_labels(d)
        rel = d["times"] - a.onset
        sf = 1.0 / np.median(np.diff(d["times"]))
        s1 = (rel >= -1e-9) & (rel < 1.0 - 1e-9)                     # the first second, as in v1
        sf_ = (rel >= full[0] - 1e-9) & (rel < full[1] - 1e-9)       # the whole condition window
        X1, t1 = d["X"][..., s1].astype(np.float32), rel[s1]
        Xf, tf = d["X"][..., sf_].astype(np.float32), rel[sf_]
        del d["X"]
        res = Parallel(n_jobs=a.jobs)(delayed(outer_fold)(X1, Xf, y, d["block"], b, t1, tf, sf, full)
                                      for b in np.unique(d["block"]))
        pred = np.full(len(y), -1)
        for te, pr, _ in res:
            pred[te] = pr
        Path("results/preds").mkdir(parents=True, exist_ok=True)
        np.save(Path("results/preds") / f"aligneeg_{a.tag}_{p.stem}.npy", pred)
        ok = pred >= 0
        chosen = Counter(r[2] for r in res)
        rows.append(dict(participant=p.stem, balanced_acc=balanced_accuracy_score(y[ok], pred[ok]),
                         chosen=";".join(f"{k}:{v}" for k, v in chosen.most_common())))
        print(p.stem, round(100 * rows[-1]["balanced_acc"], 1), rows[-1]["chosen"], flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print("mean", round(100 * pd.DataFrame(rows).balanced_acc.mean(), 1))


if __name__ == "__main__":
    main()
