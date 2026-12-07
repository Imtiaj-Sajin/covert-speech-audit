"""FROZEN_V5: the forward-model decoder with learned time-slice selection, applied unchanged to any task.

Per training fold:
  window of the task step -> per-trial linear detrend -> 50 Hz -> whitening with the rest-window
  covariance -> k = 16 word-discriminative spatial components -> one shrinkage LDA per 200 ms slice
  (100 ms step) -> the 3 slices with the highest held-out accuracy in an inner leave-one-block-out loop
  on the training blocks are kept, weighted by their accuracy above chance -> summed log-probabilities.
No information from the test block is used for any choice. Leave-one-block-out over all blocks, the same
split as the benchmark models (results/bench/).

Usage:
    python -W ignore code/forward_v5.py EPOCHS OUT.csv --window 0:2 --rest separate
    python -W ignore code/forward_v5.py EPOCHS OUT.csv --window -2:0 --rest -7:-2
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

K = 16
POWER = os.environ.get("FV5_POWER", "0") == "1"
BAND = (30.0, 95.0)


def power_features(X, times, t0, t1, n_sub=4):
    """log power in BAND per channel in n_sub equal sub-windows of the task window (n x ch*n_sub)."""
    from scipy.signal import butter, sosfiltfilt
    fs = 1 / np.median(np.diff(times))
    m = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    hi = min(BAND[1], 0.45 * fs)
    sos = butter(4, [BAND[0], hi], btype="band", fs=fs, output="sos")
    Y = sosfiltfilt(sos, X[..., m].astype(np.float64), axis=-1)
    T = Y.shape[-1] // n_sub * n_sub
    P = (Y[..., :T] ** 2).reshape(*Y.shape[:2], n_sub, -1).mean(-1)
    return np.log(P + 1e-12 * P.mean()).reshape(len(Y), -1)


def run(path, t0, t1, rest):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    X = X.astype(np.float32) if X.dtype == np.float16 else X
    fs = 1 / np.median(np.diff(times))
    S = fd.wave(X, times, t0, t1, 0.0)
    if rest == "separate":
        rt = np.arange(d["rest"].shape[-1]) / fs
        R = fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)
    else:
        r0, r1 = (float(v) for v in rest.split(":"))
        R = fd.wave(X, times, r0, r1, 0.0)
    S = np.einsum("ij,njt->nit", fd.whitener(R), S)
    H = power_features(X, times, t0, t1) if POWER else None
    pred = np.empty_like(y)
    for b in np.unique(block):
        tr, te = block != b, block == b
        pred[te], _ = v4.fit_predict(S, y, block, tr, te, min(K, S.shape[1]), H=H)
    row = dict(participant=Path(path).stem, acc=float((pred == y).mean()),
               bacc=balanced_accuracy_score(y, pred), chance=1 / len(np.unique(y)), n=len(y))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True)
    ap.add_argument("--rest", required=True)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.rest) for f in files))
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    p = ttest_1samp(df.bacc - df.chance, 0, alternative="greater").pvalue if len(df) > 2 else np.nan
    print(f"balanced {100 * df.bacc.mean():.1f}%  acc {100 * df.acc.mean():.1f}%  chance {100 * df.chance.mean():.1f}%  "
          f"above {(df.bacc > df.chance).sum()}/{len(df)}  p = {p:.3g}")


if __name__ == "__main__":
    main()
