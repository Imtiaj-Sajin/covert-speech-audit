"""Layer audit: where does word information get lost in the forward-model pipeline?

Development data only: blocks 9 and 10 of every MEG participant are locked and never read here.
On blocks 1-8 (leave-one-block-out), the same fixed read-out (shrinkage LDA on the flattened
representation, PCA to 60 first so every stage has the same capacity) is applied after each stage:

  s0 raw            window cut, original 200 Hz, 64 channels
  s1 detrend        + per-trial linear detrend
  s2 decimate       + anti-aliased decimation to 50 Hz
  s3 whiten         + rest-covariance whitening
  s4 project        + projection to the K word-discriminative spatial components
  s5 window_<a>-<b> s4 restricted to sub-windows (where in time is the information?)

A drop from one stage to the next names the layer that loses information.

Usage:
    python -W ignore code/layer_audit.py EPOCHS OUT.csv --window picture=0:2
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, resample_poly
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import forward_decoder as fd

LOCKED = (9, 10)


def readout_acc(F, y, block):
    hits = 0
    for b in np.unique(block):
        tr, te = block != b, block == b
        clf = make_pipeline(StandardScaler(), PCA(min(60, tr.sum() - 1, F.shape[1])),
                            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        clf.fit(F[tr], y[tr])
        hits += (clf.predict(F[te]) == y[te]).sum()
    return hits / len(y)


def run(path, t0, t1):
    d = np.load(path, allow_pickle=True)
    keep = ~np.isin(d["block"], LOCKED)
    X, y, block, times = d["X"][keep], d["y"][keep], d["block"][keep], d["times"]
    fs = 1 / np.median(np.diff(times))
    m = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    st = {}
    S0 = X[..., m].astype(np.float64)
    st["s0_raw_200Hz"] = S0
    S1 = detrend(S0, axis=-1, type="linear")
    st["s1_detrend"] = S1
    S2 = resample_poly(S1, 1, int(round(fs / fd.FS_OUT)), axis=-1)
    st["s2_decimate_50Hz"] = S2
    rt = np.arange(d["rest"].shape[-1]) / fs
    R = fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)
    W = fd.whitener(R)
    S3 = np.einsum("ij,njt->nit", W, S2)
    st["s3_whiten"] = S3
    rows = []
    for name, S in st.items():
        a = readout_acc(S.reshape(len(S), -1), y, block)
        rows.append(dict(participant=Path(path).stem, stage=name, acc=a))
    # s4: discriminative projection, fitted inside each fold
    hits = {f"s4_project_k{k}": 0 for k in (4, 8, 16, 32)}
    sub = {}
    T = S3.shape[-1]
    edges = np.arange(0, T + 1, int(0.2 * fd.FS_OUT))     # 200 ms sub-windows
    for b in np.unique(block):
        tr, te = block != b, block == b
        mu = np.stack([S3[tr][y[tr] == w].mean(0) for w in np.unique(y)])
        mu -= mu.mean(0)
        U, _, _ = np.linalg.svd(mu.transpose(1, 0, 2).reshape(mu.shape[1], -1), full_matrices=False)
        for k in (4, 8, 16, 32):
            P = U[:, :k].T
            Z = np.einsum("kc,nct->nkt", P, S3).reshape(len(S3), -1)
            clf = make_pipeline(StandardScaler(), PCA(min(60, tr.sum() - 1, Z.shape[1])),
                                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
            clf.fit(Z[tr], y[tr]); hits[f"s4_project_k{k}"] += (clf.predict(Z[te]) == y[te]).sum()
        P = U[:, :16].T
        Z = np.einsum("kc,nct->nkt", P, S3)
        for a_, b_ in zip(edges[:-1], edges[1:]):
            key = f"s5_win_{t0 + a_ / fd.FS_OUT:.1f}-{t0 + b_ / fd.FS_OUT:.1f}"
            F = Z[..., a_:b_].reshape(len(Z), -1)
            clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
            clf.fit(F[tr], y[tr]); sub[key] = sub.get(key, 0) + (clf.predict(F[te]) == y[te]).sum()
    for k, v in {**hits, **sub}.items():
        rows.append(dict(participant=Path(path).stem, stage=k, acc=v / len(y)))
    print(Path(path).stem, {r["stage"]: round(r["acc"], 3) for r in rows}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    name, rng = a.window.split("=")
    t0, t1 = (float(v) for v in rng.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    rows = [r for rr in Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1) for f in files) for r in rr]
    df = pd.DataFrame(rows).assign(window=name)
    df.to_csv(a.out, index=False)
    s = df.groupby("stage", sort=False).acc.agg(["mean", "min", "max"]).mul(100).round(1)
    print(s.to_string())


if __name__ == "__main__":
    main()
