"""Confound checks for a forward_decoder result in the silent window.

For each participant, leave-one-block-out, with the same decoder configuration:
  within      train silent, test silent (the result being checked)
  from_<w>    train window w (picture, action), test silent; if this matches 'within', the silent
              signal is a lingering response from w, not silent naming
  perm        within, with labels permuted inside each training block (200 times) -> null accuracy

Usage:
    FD_REP=env python -W ignore code/forward_checks.py EPOCHS OUT.csv --config no_white
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

import forward_decoder as fd

WINDOWS = {"picture": (0, 2), "action": (2, 4), "silent": (4, 6)}


def acc(dec_kw, Xtr, ytr, Xte, yte, R, T):
    dec = fd.ForwardDecoder(T, Xtr.shape[-1] - T + 1, **dec_kw).fit(Xtr, ytr, R)
    L, _ = dec.loglik(Xte)
    return int((dec.classes[L.argmax(1)] == yte).sum())


def run(path, cfg, n_perm):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    rt = np.arange(d["rest"].shape[-1]) / 200.0
    mg = 0.5 if fd.REP != "wave" else 0.0
    R = fd.prep(d["rest"], rt, rt[0] + mg, rt[-1] + 1e-6 - mg, 0.0)
    data = {w: fd.prep(X, times, t0, t1, fd.PAD) for w, (t0, t1) in WINDOWS.items()}
    T = int(round(2 * fd.FS_OUT))
    kw = dict(fd.CONFIGS[cfg])
    rng = np.random.default_rng(1)
    hits = {"within": 0, "from_picture": 0, "from_action": 0}
    perm = np.zeros(n_perm)
    for b in np.unique(block):
        tr, te = block != b, block == b
        hits["within"] += acc(kw, data["silent"][tr], y[tr], data["silent"][te], y[te], R, T)
        for w in ("picture", "action"):
            hits[f"from_{w}"] += acc(kw, data[w][tr], y[tr], data["silent"][te], y[te], R, T)
        for i in range(n_perm):
            yp = y[tr].copy()
            btr = block[tr]
            for bb in np.unique(btr):
                m = btr == bb
                yp[m] = rng.permutation(yp[m])
            perm[i] += acc(kw, data["silent"][tr], yp, data["silent"][te], y[te], R, T)
    n = len(y)
    row = dict(participant=Path(path).stem, n=n, **{k: v / n for k, v in hits.items()},
               perm_mean=perm.mean() / n, perm_p=float((1 + (perm >= hits["within"]).sum()) / (1 + n_perm)))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--config", default="no_white")
    ap.add_argument("--perm", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(f, a.config, a.perm) for f in files)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp, ttest_rel
    print(df.round(3).to_string(index=False))
    print("mean", df[["within", "from_picture", "from_action", "perm_mean"]].mean().round(4).to_dict())
    print("within vs perm  p =", ttest_rel(df.within, df.perm_mean, alternative="greater").pvalue)
    print("within vs from_picture p =", ttest_rel(df.within, df.from_picture, alternative="greater").pvalue)
    print("from_picture vs 1/6 p =", ttest_1samp(df.from_picture - 1 / 6, 0, alternative="greater").pvalue)


if __name__ == "__main__":
    main()
