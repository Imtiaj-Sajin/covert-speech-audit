"""Mechanistic analyses T1 and T2 (docs/theory_plan.md), fixed before they were computed.

T1  Euclidean alignment acts through regularisation. Leave-one-block-out shrinkage LDA with fixed
    shrinkage lambda, on the same scaled data with and without the alignment of AlignEEG (one whitening
    matrix from the training trials, code/pooled.py), for 100 ms bin features of the whole window and for
    the window mean of each channel (low-dimensional control). Also the anisotropy of the training spatial
    covariance, 1 - (tr C)^2 / (p tr C^2), on good channels.
T2  Segment leakage and within-trial stationarity. ICC(1) of each feature across the one-second segments
    of the imagined window (trial as group), averaged over features, for 100 ms bin means and log band power.

    python code/theory_analyses.py t1 --jobs 4
    python code/theory_analyses.py t2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import fractional_matrix_power
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

K = "G:/ci_data/karaone_deriv/karaone"
T1_CONDITIONS = [("meg_picture", "derivatives/epochs", 0.0, 2.0), ("meg_overt", "derivatives/epochs", 6.0, 8.0),
                 ("karaone_overt", K, 5.05, 7.05), ("karaone_prompt", K, -2.0, 0.0)]
LAMBDAS = [0.001, 0.01, 0.1, 0.3, 0.6, 0.9, "auto"]
T2_DATASETS = [("MEG", "derivatives/epochs", 4.0, 6.0), ("FEIS", "derivatives/feis", 0.0, 5.0),
               ("KaraOne", K, 0.0, 5.0), ("Chisco", "G:/ci_data/chisco_deriv/chisco", 5.0, 8.3)]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]


def bins(X, sf, width=0.1):
    n = int(round(width * sf))
    k = X.shape[-1] // n
    return X[..., :k * n].reshape(*X.shape[:2], k, n).mean(-1).reshape(len(X), -1)


def scaled_and_aligned(X, fit):
    """The preprocessing of AlignEEG (pooled.prepare) returning the scaled data before and after whitening."""
    prep = folds.FoldPrep().fit(X[fit])
    Xs = np.zeros_like(X, dtype=np.float32)
    Xs[:, prep.good] = prep._scale(X[:, prep.good])
    keep = prep._ptp(Xs[:, prep.good]) <= prep.threshold
    R = Xs[fit & keep].astype(np.float64)
    C = np.mean([x @ x.T / x.shape[1] for x in R], axis=0)
    Cg = C[np.ix_(prep.good, prep.good)]
    aniso = 1 - np.trace(Cg) ** 2 / (len(Cg) * np.trace(Cg @ Cg))
    C = C + 1e-3 * np.trace(C) / len(C) * np.eye(len(C))
    W = np.real(fractional_matrix_power(C, -0.5))
    return Xs, np.einsum("cd,ndt->nct", W, Xs).astype(np.float32), keep, aniso


def t1_participant(path, tag, t0, t1):
    d = folds.load(path)
    y = d["y"] - d["y"].min()
    rel = d["times"]
    X = d["X"][..., (rel >= t0 - 1e-9) & (rel < t1 - 1e-9)].astype(np.float32)
    sf = 1.0 / np.median(np.diff(rel))
    block = d["block"]
    preds = {(f, a, str(l)): np.full(len(y), -1) for f in ("bins", "mean") for a in ("plain", "aligned") for l in LAMBDAS}
    anis = []
    for b in np.unique(block):
        fit = block != b
        Xs, Xa, keep, aniso = scaled_and_aligned(X, fit)
        anis.append(aniso)
        tr, te = fit & keep, (block == b) & keep
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        for a, Z in (("plain", Xs), ("aligned", Xa)):
            for f, F in (("bins", bins(Z, sf)), ("mean", Z.mean(-1))):
                for l in LAMBDAS:
                    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=l)
                    preds[(f, a, str(l))][te] = clf.fit(F[tr], y[tr]).predict(F[te])
    rows = []
    for (f, a, l), p in preds.items():
        ok = p >= 0
        rows.append(dict(condition=tag, participant=path.stem, features=f, alignment=a, shrinkage=l,
                         acc=100 * balanced_accuracy_score(y[ok], p[ok])))
    return rows, dict(condition=tag, participant=path.stem, anisotropy=float(np.mean(anis)))


def run_t1(jobs):
    tasks = [(p, tag, t0, t1) for tag, root, t0, t1 in T1_CONDITIONS for p in sorted(Path(root).glob("sub-*.npz"))]
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(t1_participant)(*t) for t in tasks)
    acc = pd.DataFrame([r for rows, _ in out for r in rows])
    ani = pd.DataFrame([a for _, a in out])
    acc.to_csv("results/theory_t1_accuracy.csv", index=False)
    ani.to_csv("results/theory_t1_anisotropy.csv", index=False)
    print("saved results/theory_t1_accuracy.csv, results/theory_t1_anisotropy.csv")


def icc1(F):
    """ICC(1) per feature; F: trials x segments x features. Returns the mean over features."""
    n, k, _ = F.shape
    grand = F.mean((0, 1))
    tm = F.mean(1)
    msb = k * ((tm - grand) ** 2).sum(0) / (n - 1)
    msw = ((F - tm[:, None]) ** 2).sum((0, 1)) / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw + 1e-30)
    return float(np.nanmean(icc))


def seg_features(S, sf, kind):
    """S: trials x segments x ch x t -> trials x segments x features."""
    n, k = S.shape[:2]
    flat = S.reshape(n * k, *S.shape[2:])
    if kind == "bandpower":
        f, P = welch(flat, sf, nperseg=min(int(sf), flat.shape[-1]), axis=-1)
        F = np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in BANDS], -1) + 1e-30).reshape(n * k, -1)
    else:
        F = bins(flat, sf)
    return F.reshape(n, k, -1)


def t2_participant(name, path, t0, t1):
    d = np.load(path, mmap_mode="r")
    rel = d["times"]
    sel = np.flatnonzero((rel >= t0 - 1e-9) & (rel < t1 - 1e-9))
    X = np.asarray(d["X"][..., sel[0]:sel[-1] + 1], dtype=np.float32)
    sf = 1.0 / np.median(np.diff(rel))
    prep = folds.FoldPrep().fit(X)
    Xs, keep = prep.transform(X)
    Xs = Xs[keep]
    n = int(round(sf))
    k = Xs.shape[-1] // n
    S = np.stack([Xs[..., i * n:(i + 1) * n] for i in range(k)], 1)
    rows = [dict(dataset=name, participant=path.stem, features=kind, icc=icc1(seg_features(S, sf, kind)), segments=k)
            for kind in ("evoked", "bandpower")]
    del X, Xs, S
    return rows


def run_t2():
    rows = []
    for name, root, t0, t1 in T2_DATASETS:
        for p in sorted(Path(root).glob("sub-*.npz")):
            rows += t2_participant(name, p, t0, t1)
            print(rows[-2], rows[-1], flush=True)
    icc = pd.DataFrame(rows)
    stem = {"MEG": "meg", "FEIS": "feis", "KaraOne": "karaone", "Chisco": "chisco"}
    infl = []
    for name in stem:
        for kind in ("evoked", "bandpower"):
            a = pd.read_csv(f"results/audit_{stem[name]}_{kind}_participants.csv")
            g = a.pivot(index="participant", columns="analysis", values="acc")
            chance = 1 / {"MEG": 6, "FEIS": 16, "KaraOne": 11, "Chisco": 39}[name]  # 1/k, balanced accuracy
            for pt in g.index:
                r, b = g.loc[pt, "segments, random"], g.loc[pt, "segments, block"]
                infl.append(dict(dataset=name, participant=pt, features=kind, inflation_points=100 * (r - b),
                                 inflation_rel=(r - b) / chance))
    df = icc.merge(pd.DataFrame(infl), on=["dataset", "participant", "features"])
    df.to_csv("results/theory_t2.csv", index=False)
    print("saved results/theory_t2.csv", len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", choices=["t1", "t2"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    run_t1(a.jobs) if a.which == "t1" else run_t2()
