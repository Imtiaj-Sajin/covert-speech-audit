"""Forward model v4: time-resolved evidence accumulation.

Fix for the fault found by code/layer_audit.py: the information sits in short time slices, and a
model that weights a whole 2 s window equally drowns it in noise. v4:

  1. rest-covariance whitening (layer audit: +4 points)
  2. word-discriminative spatial projection, k components, fitted in the training fold (+5 points)
  3. the window is cut into overlapping slices (SLICE s long, STEP s apart); one shrinkage-LDA per
     slice gives per-slice class log-probabilities
  4. evidence accumulation: the slices' held-out log-probabilities (from an inner leave-one-block-out
     loop on the training blocks only) are combined by a multinomial logistic model, which learns
     how far to trust each slice. Nothing about the test block is used to pick slices.

Evaluation:
  dev     leave-one-block-out on blocks 1-8 (the blocks used to find faults)
  locked  train on blocks 1-8, test once on the locked blocks 9-10

Usage:
    python -W ignore code/forward_v4.py EPOCHS OUT.csv --window picture=0:2 [--k 8]
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

import forward_decoder as fd

LOCKED = (9, 10)
SLICE, STEP = 0.2, 0.1
COMBINER = os.environ.get("FV4_COMB", "weighted")
TOPN = int(os.environ.get("FV4_TOPN", 3))
FULL = os.environ.get("FV4_FULL", "0") == "1"


def slices(T):
    L, S = int(SLICE * fd.FS_OUT), int(STEP * fd.FS_OUT)
    out = [(a, a + L) for a in range(0, T - L + 1, S)]
    if FULL:
        out.append((0, T, "bins"))        # whole window, 100 ms bin means (spread-out information)
    return out


def project(S, y, k):
    mu = np.stack([S[y == w].mean(0) for w in np.unique(y)])
    mu -= mu.mean(0)
    U, _, _ = np.linalg.svd(mu.transpose(1, 0, 2).reshape(mu.shape[1], -1), full_matrices=False)
    return U[:, :k].T


def slice_logp(Ztr, ytr, Zte, sl):
    out = []
    for s_ in sl:
        a, b = s_[0], s_[1]
        if len(s_) == 3:
            nb = int(0.1 * fd.FS_OUT)
            f = lambda Z: Z[..., a:a + (b - a) // nb * nb].reshape(*Z.shape[:2], -1, nb).mean(-1).reshape(len(Z), -1)
        else:
            f = lambda Z: Z[..., a:b].reshape(len(Z), -1)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(f(Ztr), ytr)
        out.append(lda.predict_log_proba(f(Zte)))
    return np.concatenate(out, axis=1)            # (n, n_slices * C)


def power_logp(Htr, ytr, Hte):
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-12
    lda.fit((Htr - mu) / sd, ytr)
    return lda.predict_log_proba((Hte - mu) / sd)


def fit_predict(S, y, block, tr, te, k, H=None, return_ev=False):
    """Train on tr (with inner LOBO for the combiner), return predictions for te. H (optional, n x f):
    high-frequency log-power features, offered to the combiner as one more candidate."""
    P = project(S[tr], y[tr], k)
    Z = np.einsum("kc,nct->nkt", P, S)
    sl = slices(Z.shape[-1])
    # inner held-out slice evidence on the training blocks
    btr = block[tr]
    Ztr, ytr = Z[tr], y[tr]
    meta = np.zeros((tr.sum(), len(sl) * len(np.unique(y))))
    for b in np.unique(btr):
        i_tr, i_te = btr != b, btr == b
        Pi = project(S[tr][i_tr], ytr[i_tr], k)       # projection refitted without the inner block
        Zi = np.einsum("kc,nct->nkt", Pi, S[tr])
        meta[i_te] = slice_logp(Zi[i_tr], ytr[i_tr], Zi[i_te], sl)
    meta_te = slice_logp(Ztr, ytr, Z[te], sl)
    if H is not None:
        Htr = H[tr]
        mh = np.zeros((tr.sum(), len(np.unique(y))))
        for b in np.unique(btr):
            i_tr, i_te = btr != b, btr == b
            mh[i_te] = power_logp(Htr[i_tr], ytr[i_tr], Htr[i_te])
        meta = np.concatenate([meta, mh], axis=1)
        meta_te = np.concatenate([meta_te, power_logp(Htr, ytr, H[te])], axis=1)
        sl = list(sl) + [("power",)]
    classes = np.unique(ytr)
    C = len(classes)
    if COMBINER == "logistic":
        comb = LogisticRegression(C=0.05, max_iter=2000).fit(meta, ytr)
        return comb.predict(meta_te), comb
    # reliability-weighted evidence accumulation: each slice's weight is its held-out information
    # (mean log-prob of the true class above chance) on the training blocks; slices at or below
    # chance get weight 0; the test evidence is the weighted sum of slice log-probabilities
    ci = np.searchsorted(classes, ytr)
    lp = meta.reshape(len(meta), len(sl), C)
    # reliability = held-out accuracy above chance (log-probabilities of shrinkage LDA are badly
    # overconfident out of sample, so a log-score made every slice look worse than chance)
    info = (lp.argmax(2) == ci[:, None]).mean(0) - 1.0 / C
    w = np.maximum(info, 0.0)
    if COMBINER == "top":
        # keep only the TOPN most informative slices (by held-out training evidence), weight ∝ info
        cut = np.sort(w)[-TOPN] if len(w) >= TOPN else 0
        w = np.where(w >= cut, w, 0.0)
    if COMBINER == "fixed":                      # diagnostic only: one named slice
        w = np.zeros_like(w); w[int(os.environ["FV4_SLICE"])] = 1.0
    if w.sum() == 0:
        w = np.ones_like(w)
    ev = np.einsum("nsc,s->nc", meta_te.reshape(len(meta_te), len(sl), C), w)
    if return_ev:
        return classes[ev.argmax(1)], ev, float(w[w > 0].mean()) if (w > 0).any() else 0.0
    return classes[ev.argmax(1)], w


def run(path, t0, t1, k):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    S = fd.wave(X, times, t0, t1, 0.0)
    rt = np.arange(d["rest"].shape[-1]) / 200.0
    S = np.einsum("ij,njt->nit", fd.whitener(fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)), S)
    dev = ~np.isin(block, LOCKED)
    # dev: leave-one-block-out over blocks 1-8
    hits = 0
    for b in np.unique(block[dev]):
        tr, te = dev & (block != b), block == b
        pred, _ = fit_predict(S, y, block, tr, te, k)
        hits += (pred == y[te]).sum()
    dev_acc = hits / dev.sum()
    # locked: train on all dev blocks, test once on blocks 9-10
    lk = ~dev
    pred, _ = fit_predict(S, y, block, dev, lk, k)
    locked_acc = (pred == y[lk]).mean()
    row = dict(participant=Path(path).stem, dev_acc=dev_acc, locked_acc=locked_acc,
               n_dev=int(dev.sum()), n_locked=int(lk.sum()))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    name, rng = a.window.split("=")
    t0, t1 = (float(v) for v in rng.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.k) for f in files)).assign(window=name)
    df.to_csv(a.out, index=False)
    print(df.round(3).to_string(index=False))
    print("mean dev", round(100 * df.dev_acc.mean(), 1), " mean locked", round(100 * df.locked_acc.mean(), 1))


if __name__ == "__main__":
    main()
