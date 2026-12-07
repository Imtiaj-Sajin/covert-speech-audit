"""Carry-over check for FROZEN_V5 in a window: decode the PREVIOUS trial's word (same block) with the
identical model, and the current word on the same trial subset. If the previous word is decoded as well as
the current one, the window's information can be carry-over rather than the current step.

    python -W ignore code/forward_v5_carryover.py EPOCHS OUT.csv --window 4:6 --rest separate
"""
import argparse
import glob
import os
from pathlib import Path

os.environ.setdefault("FV4_COMB", "top")
os.environ.setdefault("FV4_TOPN", "3")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import forward_decoder as fd
import forward_v4 as v4


def run(path, t0, t1, rest):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    fs = 1 / np.median(np.diff(times))
    keep = np.r_[False, block[1:] == block[:-1]]
    prev = np.r_[-1, y[:-1]]
    S = fd.wave(X, times, t0, t1, 0.0)
    if rest == "separate":
        rt = np.arange(d["rest"].shape[-1]) / fs
        R = fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)
    else:
        r0, r1 = (float(v) for v in rest.split(":"))
        R = fd.wave(X, times, r0, r1, 0.0)
    S = np.einsum("ij,njt->nit", fd.whitener(R), S)[keep]
    yc, yp, bk = y[keep], prev[keep], block[keep]
    out = {}
    for name, lab in (("current", yc), ("previous", yp)):
        pred = np.empty_like(lab)
        for b in np.unique(bk):
            tr, te = bk != b, bk == b
            pred[te], _ = v4.fit_predict(S, lab, bk, tr, te, 16)
        out[name] = balanced_accuracy_score(lab, pred)
    row = dict(participant=Path(path).stem, **out)
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    from joblib import Parallel, delayed
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.rest)
                                              for f in sorted(glob.glob(os.path.join(a.epochs, "*.npz")))))
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    C = 6 if "epochs" in a.epochs else None
    for c in ("current", "previous"):
        ch = 1 / 6 if C else np.nan
        print(c, round(100 * df[c].mean(), 1), "above", int((df[c] > ch).sum()), "/", len(df),
              "p =", round(ttest_1samp(df[c] - ch, 0, alternative="greater").pvalue, 4))


if __name__ == "__main__":
    main()
