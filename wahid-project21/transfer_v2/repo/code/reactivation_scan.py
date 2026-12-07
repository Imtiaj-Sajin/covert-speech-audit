"""Hypothesis H1 (timing): the silent-naming code is the picture code, reactivated at an unknown
moment on each trial. Averaging over trials at fixed latency would erase it; a latent-onset model
recovers it.

Model. A decoder D is trained on the picture response (0.2-0.4 s, whitened, k discriminative
components, shrinkage LDA; the v4 configuration that gives 48% on picture). For a test trial x and
every slice start s in the epoch, D gives log p(w | x_s). With the onset tau a latent variable with
a uniform prior over the slices of a window,

    log p(w | x, window) = logsumexp_s log p(w | x_s) - log |S|      (marginal over onset)

The decision is argmax_w. Leave-one-block-out: D never sees the test block.

Outputs per participant:
  curve       accuracy of D at every slice start from -0.5 s to 7.8 s (temporal generalisation)
  latent_<W>  accuracy of the onset-marginalised decision within window W
  prev_<W>    the same decision scored against the PREVIOUS trial's word (carry-over control)
  pre         window -0.5-0 s, before the picture: must be at chance (negative control)

Usage:
    python -W ignore code/reactivation_scan.py EPOCHS OUT_PREFIX
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import forward_decoder as fd
import forward_v4 as v4

TRAIN = tuple(float(v) for v in os.environ.get("RS_TRAIN", "0.2:0.4").split(":"))
WINDOWS = {"pre": (-0.5, 0.0), "picture_late": (0.6, 2.0), "action": (2.0, 4.0),
           "silent": (4.0, 6.0), "overt": (6.0, 8.0)}
K = 16
STEP = 0.05
JIT = float(os.environ.get('RS_JIT', 0.0))


def run(path):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    t_first, t_last = times[0], times[-1] + 1 / 200.0
    S = fd.wave(X, times, t_first, t_last, 0.0)                         # whole epoch, 50 Hz
    rt = np.arange(d["rest"].shape[-1]) / 200.0
    S = np.einsum("ij,njt->nit", fd.whitener(fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)), S)
    tt = t_first + np.arange(S.shape[-1]) / fd.FS_OUT
    L = int(round((TRAIN[1] - TRAIN[0]) * fd.FS_OUT))
    a0 = int(round((TRAIN[0] - t_first) * fd.FS_OUT))
    starts = np.arange(0, S.shape[-1] - L + 1, int(round(STEP * fd.FS_OUT)))
    classes = np.unique(y)
    LP = np.zeros((len(y), len(starts), len(classes)))
    for b in np.unique(block):
        tr, te = block != b, block == b
        P = v4.project(S[tr][..., a0:a0 + L], y[tr], K)
        Z = np.einsum("kc,nct->nkt", P, S)
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        # shift-group averaging: train on every shift of the training slice within +-JIT s, so
        # the decoder learns the word code marginalised over latency instead of one exact instant
        J = int(round(JIT * fd.FS_OUT))
        sh = range(-J, J + 1)
        Ftr = np.concatenate([Z[tr][..., a0 + d:a0 + d + L].reshape(tr.sum(), -1) for d in sh])
        lda.fit(Ftr, np.tile(y[tr], len(sh)))
        for j, s in enumerate(starts):
            LP[te, j] = lda.predict_log_proba(Z[te][..., s:s + L].reshape(te.sum(), -1))
    ci = np.searchsorted(classes, y)
    # previous trial's word, within the same block only
    prev = np.full(len(y), -1)
    for i in range(1, len(y)):
        if block[i] == block[i - 1]:
            prev[i] = np.searchsorted(classes, y[i - 1])
    t_start = tt[starts]
    curve = (LP.argmax(2) == ci[:, None]).mean(0)
    curve_prev = np.array([(LP[prev >= 0, j].argmax(1) == prev[prev >= 0]).mean() for j in range(len(starts))])
    row = dict(participant=Path(path).stem)
    for w, (lo, hi) in WINDOWS.items():
        m = (t_start >= lo - 1e-9) & (t_start + L / fd.FS_OUT <= hi + 1e-9)
        lat = logsumexp(LP[:, m], axis=1)
        row[f"latent_{w}"] = (lat.argmax(1) == ci).mean()
        row[f"mean_{w}"] = (LP[:, m].mean(1).argmax(1) == ci).mean()
        row[f"prev_{w}"] = (lat[prev >= 0].argmax(1) == prev[prev >= 0]).mean()
    curves = pd.DataFrame(dict(participant=Path(path).stem, t=t_start, acc=curve, acc_prev=curve_prev))
    print(row, flush=True)
    return row, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out_prefix")
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.jobs)(delayed(run)(f) for f in sorted(glob.glob(os.path.join(a.epochs, "*.npz"))))
    rows = pd.DataFrame([r for r, _ in res]); curves = pd.concat([c for _, c in res])
    rows.to_csv(a.out_prefix + "_windows.csv", index=False)
    curves.to_csv(a.out_prefix + "_curve.csv", index=False)
    from scipy.stats import ttest_1samp
    out = []
    for c in rows.columns[1:]:
        out.append(dict(measure=c, mean=100 * rows[c].mean(), above=int((rows[c] > 1 / 6).sum()),
                        p=ttest_1samp(rows[c] - 1 / 6, 0, alternative="greater").pvalue))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    g = curves.groupby("t")[["acc", "acc_prev"]].mean().mul(100).round(1)
    print(g.iloc[::4].to_string())


if __name__ == "__main__":
    main()
