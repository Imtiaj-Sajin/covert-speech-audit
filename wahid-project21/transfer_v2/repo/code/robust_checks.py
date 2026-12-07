"""Robustness of the silent-naming result and of checks C3 and C4 (response to review).

For shrinkage LDA and the latency-tolerant decoder, leave-one-block-out, preprocessing fitted on
training blocks, predictions saved as checks_<decoder>_<condition>_sub-<id>.npy for code/stats.py
--checks (one permutation set per participant):
  win_<t0>-<t1>   silent naming restricted to a sub-window
  dc_removed      each trial's window mean subtracted per channel
  speech_excl     trials whose overt speech began before 6.2 s removed (code/speech_onset.py)
  c3_phase_d<i>   phase-randomised surrogates, independent draws (the paper's C3 used one draw)
  c3_gauss_d<i>   covariance-matched Gaussian surrogates, independent draws
  c4_artic_kpos   articulation components only, in folds where the permutation rule found k >= 1
  c4_random_d<i>  k random orthonormal spatial filters (k as found, at least 1): null for C4
  c4_lowlambda    the k filters with the smallest overt/silent variance ratio

    python code/robust_checks.py derivatives/epochs --onsets results/speech_onset.csv --preds results/preds_robust
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import articulation as ar
import folds
import latency_checks as LC
import validity_checks as V

N_DRAWS = 20
WINDOWS = [(4.0, 5.0), (4.0, 5.5), (4.5, 6.0), (5.0, 6.0)]


def fold_key(tr):
    return hash(tr.tobytes())


def run(path, decoder, onsets, out):
    LC.DECODER = decoder
    d = folds.load(path)
    y, block = d["y"] - d["y"].min(), d["block"]
    s = folds.window(d["X"], d["times"], "silent")
    overt = folds.window(d["X"], d["times"], "overt")
    preds = {}
    for t0, t1 in WINDOWS:
        w = LC.cut(d, t0, t1)
        preds[f"win_{t0:.1f}-{t1:.1f}"] = LC.lobo(w, w, y, block)
    dc = (s - s.mean(-1, keepdims=True)).astype(np.float32)
    preds["dc_removed"] = LC.lobo(dc, dc, y, block)
    if onsets is not None:
        on = onsets[onsets.participant == path.stem].sort_values("trial").onset_s.values
        ye = np.where(on < 6.2, -1, y)  # NaN (no voice key) compares False: trial kept
        preds["speech_excl"] = LC.lobo(s, s, ye, block)
    for i in range(N_DRAWS):
        rng = np.random.RandomState(1000 + i)
        ph = V.phase_randomise(s, rng)
        preds[f"c3_phase_d{i}"] = LC.lobo(ph, ph, y, block)
        g = V.gaussian_like(s, rng)
        preds[f"c3_gauss_d{i}"] = LC.lobo(g, g, y, block)

    # articulation subspace once per fold, then component sets that reuse it
    cache = {}

    def subspace(prep, tr):
        key = fold_key(tr)
        if key not in cache:
            Xo, ko = prep.transform(overt[tr])
            Xs, ks = prep.transform(s[tr])
            asp = ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs[ks])
            _, W = ar._geig(ar._mean_cov(Xo[ko]), ar._mean_cov(Xs[ks]))
            cache[key] = (asp.k, W)
        return cache[key]

    def only(kind, draw=None):
        def fit(prep, tr, Xs, ys):
            k, W = subspace(prep, tr)
            kk = max(k, 1)
            if kind == "artic":
                return W[:, :kk].T
            if kind == "low":
                return W[:, -kk:].T
            q, _ = np.linalg.qr(np.random.RandomState(draw * 7919 + fold_key(tr) % 7919)
                                .standard_normal((W.shape[0], kk)))
            return q.T
        return fit

    art = LC.lobo(s, s, y, block, transform=only("artic"))
    kpos = np.zeros(len(y), bool)
    for b in np.unique(block):  # test trials of folds with k >= 1
        tr = (block != b) & (y >= 0)
        prep = folds.FoldPrep().fit(s[tr])
        kpos[block == b] = subspace(prep, tr)[0] >= 1
    preds["c4_artic_kpos"] = np.where(kpos, art, -1)
    preds["c4_lowlambda"] = LC.lobo(s, s, y, block, transform=only("low"))
    for i in range(N_DRAWS):
        preds[f"c4_random_d{i}"] = LC.lobo(s, s, y, block, transform=only("random", i))
    for k, v in preds.items():
        np.save(out / f"checks_{decoder}_{k}_{path.stem}.npy", v)
    print(f"{path.stem} {decoder}: {len(preds)} conditions, k>=1 in {kpos.mean():.0%} of trials", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onsets", type=Path)
    ap.add_argument("--preds", type=Path, default=Path("results/preds_robust"))
    ap.add_argument("--decoders", nargs="+", default=["lda", "latency"])
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    a.preds.mkdir(parents=True, exist_ok=True)
    onsets = pd.read_csv(a.onsets) if a.onsets else None
    paths = sorted(a.epochs.glob("sub-*.npz"))
    Parallel(n_jobs=a.jobs)(delayed(run)(p, dec, onsets, a.preds) for dec in a.decoders for p in paths)


if __name__ == "__main__":
    main()
