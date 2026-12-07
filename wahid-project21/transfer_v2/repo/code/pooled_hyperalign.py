"""Hypothesis H3 (too few trials per person): pool participants in a shared space.

Each participant's whitened sensor data are mapped to a common k-dimensional space by generalized
Procrustes on the PICTURE-step word templates (class means, 0-0.6 s). The picture code is strong (48%),
so the alignment is reliable, and silent-naming labels are never used to build it.

For a target participant and a held-out block b:
  - alignment templates of the target use only its training blocks (block b excluded);
  - the decoder is trained on every other participant's trials (all blocks) plus the target's training
    blocks, all mapped to the shared space; it is tested on block b of the target.
Features: shared-space time course of the window in 100 ms bins; shrinkage LDA.

Modes: 'within' (target only, same features: the no-pooling reference), 'pooled' (sensor space, no
alignment), 'hyper' (Procrustes-aligned). Windows: picture 0-2 (positive control) and silent 4-6.

Usage:
    python -W ignore code/pooled_hyperalign.py EPOCHS OUT.csv
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import forward_decoder as fd

K = 24
ALIGN = (0.0, 0.6)
WINDOWS = {"picture": (0.0, 2.0), "silent": (4.0, 6.0)}
BIN = 5            # samples at 50 Hz = 100 ms


def load(path):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    rt = np.arange(d["rest"].shape[-1]) / 200.0
    W = fd.whitener(fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0))
    out = dict(name=Path(path).stem, y=y, block=block)
    out["align"] = np.einsum("ij,njt->nit", W, fd.wave(X, times, *ALIGN, 0.0))
    for w, (t0, t1) in WINDOWS.items():
        out[w] = np.einsum("ij,njt->nit", W, fd.wave(X, times, t0, t1, 0.0))
    return out


def template(A, y, mask):
    """(ch, C*T) matrix of centred class means over trials in mask."""
    mu = np.stack([A[mask & (y == w)].mean(0) for w in np.unique(y)])
    mu -= mu.mean(0)
    return mu.transpose(1, 0, 2).reshape(mu.shape[1], -1)


def gpa(temps, iters=10):
    """Generalized Procrustes: maps R_i (ch_i x K) so that R_i^T M_i ~ G (K x C*T)."""
    U, s, Vt = np.linalg.svd(np.concatenate(temps, axis=0), full_matrices=False)
    G = (s[:K, None] * Vt[:K])                                 # initial shared template
    for _ in range(iters):
        Rs = []
        for M in temps:
            # semi-orthogonal R (ch x K, R^T R = I) minimising |M^T R - G^T|: R = U V^T, M G^T = U S V^T
            U_, _, Vt_ = np.linalg.svd(M @ G.T, full_matrices=False)
            Rs.append(U_ @ Vt_)
        G = np.mean([R.T @ M for R, M in zip(Rs, temps)], axis=0)
    return Rs


def feats(S, R):
    Z = np.einsum("ck,nct->nkt", R, S)
    n, k, T = Z.shape
    return Z[..., :T // BIN * BIN].reshape(n, k, T // BIN, BIN).mean(-1).reshape(n, -1)


def run_target(P, ti, window):
    tgt = P[ti]
    hits = {"within": 0, "pooled": 0, "hyper": 0}
    for b in np.unique(tgt["block"]):
        trm = tgt["block"] != b
        te = ~trm
        # alignment: target from its training blocks only; others from all their trials
        temps = [template(p["align"], p["y"], trm if i == ti else np.ones(len(p["y"]), bool))
                 for i, p in enumerate(P)]
        Rs = gpa(temps)
        # within: target only, its own map
        Ftr = feats(tgt[window][trm], Rs[ti]); Fte = feats(tgt[window][te], Rs[ti])
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ftr, tgt["y"][trm])
        hits["within"] += (lda.predict(Fte) == tgt["y"][te]).sum()
        # hyper: everyone in the shared space
        Fs, ys = [Ftr], [tgt["y"][trm]]
        for i, p in enumerate(P):
            if i != ti:
                Fs.append(feats(p[window], Rs[i])); ys.append(p["y"])
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(np.concatenate(Fs), np.concatenate(ys))
        hits["hyper"] += (lda.predict(Fte) == tgt["y"][te]).sum()
        # pooled: identity map on the whitened sensors (same channel set), reduced by the pooled templates
        U, _, _ = np.linalg.svd(np.mean(temps, axis=0), full_matrices=False)
        R0 = U[:, :K]
        Fs = [feats(tgt[window][trm], R0)] + [feats(p[window], R0) for i, p in enumerate(P) if i != ti]
        ys = [tgt["y"][trm]] + [p["y"] for i, p in enumerate(P) if i != ti]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(np.concatenate(Fs), np.concatenate(ys))
        hits["pooled"] += (lda.predict(feats(tgt[window][te], R0)) == tgt["y"][te]).sum()
    n = len(tgt["y"])
    row = dict(participant=tgt["name"], window=window, **{k: v / n for k, v in hits.items()})
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    P = [load(f) for f in files]
    chs = {np.load(f)["ch_names"].tobytes() for f in files}
    print("same channel set across participants:", len(chs) == 1, flush=True)
    from joblib import Parallel, delayed
    rows = Parallel(n_jobs=a.jobs)(delayed(run_target)(P, i, w) for w in WINDOWS for i in range(len(P)))
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp, wilcoxon
    for w, g in df.groupby("window", sort=False):
        print(f"== {w}")
        for m in ("within", "pooled", "hyper"):
            print(f"  {m:7s} {100 * g[m].mean():5.1f}%  above {(g[m] > 1 / 6).sum()}/7  "
                  f"p = {ttest_1samp(g[m] - 1 / 6, 0, alternative='greater').pvalue:.3g}")
        print("  hyper vs within: ahead", (g.hyper > g.within).sum(), "/7, Wilcoxon p",
              round(wilcoxon(g.hyper, g.within).pvalue, 3))


if __name__ == "__main__":
    main()
