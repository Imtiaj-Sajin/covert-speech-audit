"""v8: many complementary experts, pooled by maximum likelihood on inner held-out blocks.

Covariance experts build on xDAWN covariances and the tangent space (Barachant; to be cited).
  x     broadband xDAWN + tangent space (identical to the benchmark baseline)
  xfb   the same, per frequency band, features concatenated
  xtw   the same, in four overlapping time windows (50 % of the trial each)
  xlag  the same on a time-lag embedded signal (xDAWN components at 0, 20, 40, 60 ms)
  fbts  filter-bank tangent space of PCA-reduced channels (induced activity, no templates)
  e     v5 evoked expert          q   log-normal band-power expert
Trials and preprocessing: folds.FoldPrep fitted on the training blocks, as the benchmark.
Pooling: log p = sum_k a_k log p_k, a_k >= 0 by ridge maximum likelihood on inner held-out blocks.

    python v8.py EPOCHS OUTDIR TAG --window 6:8 --rest separate [--maxblock 8]   (development)
    python v8.py EPOCHS OUTDIR TAG --window 6:8 --rest separate                  (all blocks)
All per-trial log-probabilities (inner and test) are saved, so pooling can be re-done offline.
"""
import argparse
import glob
import os
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
# The frozen decoder as it was run (top-3 slices in the evoked expert). Added after the runs: before, joblib workers
# inherited these from forward_v6 while --jobs 1 would have used forward_v4's default. Must precede the imports.
os.environ["FV4_COMB"], os.environ["FV4_TOPN"] = "top", "3"

import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

import folds
import forward_v4 as v4
import forward_v6 as v6
from v7_dev import norm, pool_weights

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (55, 95)]
NAMES = ["x", "xfb", "xtw", "xlag", "fbts", "e", "q"]


def bandpass(X, sf, lo, hi):
    sos = butter(4, [lo, min(hi, 0.45 * sf)], btype="band", fs=sf, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def xd_ts(X, y, tr, nfilter=4):
    try:
        xd = XdawnCovariances(nfilter=nfilter, estimator="oas").fit(X[tr], y[tr])
    except np.linalg.LinAlgError:
        A = np.concatenate(list(X[tr]), 1)
        e, V = np.linalg.eigh(A @ A.T)
        X = np.einsum("kc,nct->nkt", V[:, e > 1e-8 * e[-1]].T, X)
        xd = XdawnCovariances(nfilter=nfilter, estimator="oas").fit(X[tr], y[tr])
    return tangent(xd.transform(X), tr)


def tangent(C, tr):
    """tangent space at the training mean. Only if that fails numerically (near-degenerate covariances):
    add a ridge of 1e-6 of the mean variance, and if it still fails use the log-Euclidean mean."""
    try:
        return TangentSpace().fit(C[tr]).transform(C)
    except (np.linalg.LinAlgError, ValueError):
        p = C.shape[-1]
        C = C + 1e-6 * np.einsum("ncc->", C) / (len(C) * p) * np.eye(p)
        print("tangent space fallback: ridge", flush=True)
        try:
            return TangentSpace().fit(C[tr]).transform(C)
        except (np.linalg.LinAlgError, ValueError):
            print("tangent space fallback: log-Euclidean mean", flush=True)
            return TangentSpace(metric="logeuclid").fit(C[tr]).transform(C)


def logreg_lp(F, y, tr, te, C=1.0, scale=False):
    if scale:
        F = StandardScaler().fit(F[tr]).transform(F)
    return LogisticRegression(C=C, max_iter=3000).fit(F[tr], y[tr]).predict_log_proba(F[te])


def features(Xs, Xb, y, tr, sf):
    """all fold-fitted covariance features (supervised parts use the trials in tr only)."""
    T = Xs.shape[-1]
    F = {"x": (xd_ts(Xs, y, tr), 1.0, False)}
    F["xfb"] = (np.concatenate([xd_ts(B, y, tr, 2) for B in Xb], 1), 0.01, True)
    L = T // 2
    starts = np.linspace(0, T - L, 4).astype(int)
    F["xtw"] = (np.concatenate([xd_ts(Xs[..., s:s + L], y, tr, 2) for s in starts], 1), 0.01, True)
    # time-lag embedding of the strongest xDAWN components
    from pyriemann.spatialfilters import Xdawn
    Z = Xdawn(nfilter=2, estimator="oas").fit(Xs[tr], y[tr]).transform(Xs)
    step = max(int(round(0.02 * sf)), 1)
    Zl = np.concatenate([Z[..., k * step:T - (3 - k) * step] for k in range(4)], 1)
    F["xlag"] = (xd_ts(Zl, y, tr, 4), 0.1, True)
    parts = []
    _, _, Vt = np.linalg.svd(np.concatenate(list(Xs[tr]), 1).T[::4], full_matrices=False)
    P = Vt[:16]
    for B in Xb:
        C = Covariances("oas").transform(np.einsum("kc,nct->nkt", P, B))
        parts.append(tangent(C, tr))
    F["fbts"] = (np.concatenate(parts, 1), 0.01, True)
    return F


FLOOR = np.log(1e-12)


def pad(lp, have, want):
    """columns for the classes in `want`; classes absent from the training subset get a floor."""
    if len(have) == len(want):
        return lp
    out = np.full((len(lp), len(want)), FLOOR)
    out[:, np.searchsorted(want, have)] = lp
    return out


def experts(S, Cs, Xs, Xb, y, block, tr, te, sf):
    """log-probabilities (n_te x all classes) of the experts for the trials in te."""
    if not hasattr(v4, "slice_logp_original"):  # inside the call, so that every worker process does it, once
        v4.slice_logp_original = v4.slice_logp
    every = np.unique(y)
    have = np.unique(y[tr])
    if len(np.unique(block[tr])) < 2:      # one training block only: v4 needs two, use contiguous halves
        block = block * 10
        idx = np.flatnonzero(tr)
        block[idx[len(idx) // 2:]] += 1
    out = {k: norm(pad(logreg_lp(F, y, tr, te, C, sc), have, every))
           for k, (F, C, sc) in features(Xs, Xb, y, tr, sf).items()}

    def slice_logp(Ztr, ytr, Zte, sl):
        lp = v4.slice_logp_original(Ztr, ytr, Zte, sl)
        got = np.unique(ytr)
        if len(got) == len(have):
            return lp
        lp = lp.reshape(len(Zte) * len(sl), len(got))
        return pad(lp, got, have).reshape(len(Zte), -1)

    v4.slice_logp = slice_logp
    ye = np.where(tr, y, have[0])          # labels outside the training set are never used to fit
    _, ev, _ = v4.fit_predict(S, ye, block, tr, te, min(16, S.shape[1]), return_ev=True)
    out["e"] = norm(pad(ev, have, every))
    out["q"] = norm(pad(v6.lda_logp(v6.logpow_features(Cs, tr, y, 8), y, tr, te), have, every))
    return out


def run(path, t0, t1, rest, outdir, tag, maxblock):
    out = Path(outdir) / f"{tag}_{Path(path).stem}.npz"
    if out.exists():
        return
    start = time.time()
    X, y, block, times, S = v6.load(path, t0, t1, rest)
    sf = float(1.0 / np.median(np.diff(times)))
    rel = times - t0
    Xw = X[..., (rel >= -1e-9) & (rel < t1 - t0 - 1e-9)].astype(np.float32)
    Cs = [v6.band_covs(X, times, t0, t1, b, 4)[0] for b in v6.BANDS6]
    classes, yi = np.unique(y, return_inverse=True)
    use = block <= maxblock
    n, C = len(y), len(classes)
    test = {k: np.zeros((n, C)) for k in NAMES}
    scored = np.zeros(n, bool)
    weights, pool = [], np.zeros((n, C))
    inners = {}
    for b in np.unique(block[use]):
        tr0 = use & (block != b)
        prep = folds.FoldPrep().fit(Xw[tr0])
        Xs, keep = prep.transform(Xw)
        Xs = Xs.astype(np.float64)
        Xb = [bandpass(Xs, sf, lo, hi) for lo, hi in BANDS if lo < 0.45 * sf - 2]
        tr, te = tr0 & keep, (block == b) & keep
        if te.sum() == 0:
            continue
        inner = {k: np.zeros((n, C)) for k in NAMES}
        ub = np.unique(block[tr])
        seen = np.zeros(n, bool)
        for grp in np.array_split(ub, min(4, len(ub))):      # grouped inner folds
            ite = tr & np.isin(block, grp)
            itr = tr & ~np.isin(block, grp)
            seen[ite] = np.isin(y[ite], y[itr])
            for k, v in experts(S, Cs, Xs, Xb, y, block, itr, ite, sf).items():
                inner[k][ite] = v
        t = experts(S, Cs, Xs, Xb, y, block, tr, te, sf)
        a = pool_weights(np.stack([inner[k][tr & seen] for k in NAMES]), yi[tr & seen])
        pool[te] = np.tensordot(a, np.stack([t[k] for k in NAMES]), 1)
        for k in NAMES:
            test[k][te] = t[k]
            inners[f"inner_{k}_{b}"] = inner[k][tr].astype(np.float32)
        inners[f"tr_{b}"], inners[f"te_{b}"] = tr, te
        scored |= te
        weights.append(a)
    np.savez(out, y=yi, block=block, scored=scored, pool=pool, weights=np.array(weights),
             **{f"test_{k}": test[k] for k in NAMES}, **inners)
    acc = {k: round(100 * balanced_accuracy_score(yi[scored], test[k][scored].argmax(1)), 1) for k in NAMES}
    acc["pool"] = round(100 * balanced_accuracy_score(yi[scored], pool[scored].argmax(1)), 1)
    print(tag, Path(path).stem, acc, f"{time.time() - start:.0f}s", flush=True)


def summarise(outdir, tag):
    rows = []
    for f in sorted(Path(outdir).glob(f"{tag}_sub-*.npz")):
        d = np.load(f)
        s = d["scored"]
        r = {k: balanced_accuracy_score(d["y"][s], d[f"test_{k}"][s].argmax(1)) for k in NAMES}
        r["pool"] = balanced_accuracy_score(d["y"][s], d["pool"][s].argmax(1))
        rows.append(dict(participant=f.stem[len(tag) + 1:], chance=1 / d["pool"].shape[1], **r))
    df = pd.DataFrame(rows)
    df.to_csv(Path(outdir) / f"{tag}.csv", index=False)
    print((100 * df.drop(columns="participant").mean()).round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("outdir"); ap.add_argument("tag")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--maxblock", type=int, default=10**9)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.rest, a.outdir, a.tag, a.maxblock) for f in files)
    summarise(a.outdir, a.tag)
    print("V8_DONE", a.tag)


if __name__ == "__main__":
    main()
