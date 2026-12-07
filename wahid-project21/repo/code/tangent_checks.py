"""Checks C1-C4 and robustness for the two Riemannian decoders (response to review).

Under the fixed-effects group test with max-T correction, filter-bank tangent space exceeded chance
in its family, and broadband tangent space (a planned decoder) came close, so the decision rule is
applied to both. Same features and classifier as code/explore_silent.py (OAS covariance, Riemannian
tangent space, standardised logistic regression; filter bank: 4-8, 8-13, 13-30, 30-40 Hz, filtered on
the full epoch before the window is cut), leave-one-block-out, preprocessing fitted on training
blocks. Conditions (predictions saved as checks_<decoder>_<condition>_sub-<id>.npy):
  silent, c1_prestimulus (-0.5-0 s), c2_picture_to_silent, c2_action_to_silent, c2_last_second
  (5-6 s), c2_mid_second (4.5-5.5 s), c4_overt_to_silent, c4_articulation_only (strongest component
  if none passes), c4_articulation_removed, win_4.0-5.0, win_4.5-6.0, speech_excl (speech before
  6.2 s), c3_phase_d<i> and c3_gauss_d<i> (surrogates of the broadband window, then filtered),
  c4_random_d<i> (k random spatial filters)

    python code/tangent_checks.py derivatives/epochs --onsets results/speech_onset.csv --preds results/preds_robust
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.filter import filter_data

import articulation as ar
import folds
import validity_checks as V
from explore_silent import BANDS, SFREQ, logreg, tangent_features

N_DRAWS = 10
FILTERS = {"tangent": {"broad": None}, "fbtangent": {b: f for b, f in BANDS.items()}}


def bandpass(X, f):
    return X if f is None else filter_data(X.astype(np.float64), SFREQ, *f, verbose=False).astype(np.float32)


def cut(X, times, t0, t1):
    return X[..., (times >= t0 - 1e-9) & (times < t1 - 1e-9)]


def lobo(src, dst, y, block, transform=None):
    """src, dst: dict band -> (trials, channels, times); the broadband entry fits preprocessing."""
    ref = next(iter(src.values())) if "broad" in src else src["_broad"]
    ref_dst = next(iter(dst.values())) if "broad" in dst else dst["_broad"]
    bands = [b for b in src if b != "_broad"]
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = (block != b) & (y >= 0), (block == b) & (y >= 0)
        prep = folds.FoldPrep().fit(ref[tr])
        ktr, kte = prep.transform(ref[tr])[1], prep.transform(ref_dst[te])[1]
        P = transform(prep, tr) if transform is not None else None
        Ftr, Fte = [], []
        for name in bands:
            Btr = ((src[name][tr][:, prep.good] - prep.center) / prep.scale)[ktr]
            Bte = ((dst[name][te][:, prep.good] - prep.center) / prep.scale)[kte]
            if P is not None:
                Btr, Bte = np.einsum("cd,ndt->nct", P, Btr), np.einsum("cd,ndt->nct", P, Bte)
            a, c = tangent_features(Btr, Bte)
            Ftr.append(a)
            Fte.append(c)
        p = np.full(te.sum(), -1)
        p[kte] = logreg().fit(np.hstack(Ftr), y[tr][ktr]).predict(np.hstack(Fte))
        pred[te] = p
    return pred


def run(path, decoder, onsets, out):
    d = folds.load(path)
    y, block, t = d["y"] - d["y"].min(), d["block"], d["times"]
    full = {b: bandpass(d["X"], f) for b, f in FILTERS[decoder].items()}
    if "broad" not in full:
        full["_broad"] = d["X"]

    def win(t0, t1):
        return {b: cut(X, t, t0, t1) for b, X in full.items()}

    def from_broad(Xw):  # surrogate of the broadband window, then the same filters
        dct = {b: bandpass(Xw, f) for b, f in FILTERS[decoder].items()}
        if "broad" not in dct:
            dct["_broad"] = Xw
        return dct

    s = win(4.0, 6.0)
    overt = cut(d["X"], t, 6.0, 8.0)
    preds = {"silent": lobo(s, s, y, block),
             "c1_prestimulus": lobo(win(-0.5, 0.0), win(-0.5, 0.0), y, block),
             "c2_picture_to_silent": lobo(win(0.0, 2.0), s, y, block),
             "c2_action_to_silent": lobo(win(2.0, 4.0), s, y, block),
             "c2_last_second": lobo(win(5.0, 6.0), win(5.0, 6.0), y, block),
             "c2_mid_second": lobo(win(4.5, 5.5), win(4.5, 5.5), y, block),
             "c4_overt_to_silent": lobo(win(6.0, 8.0), s, y, block),
             "win_4.0-5.0": lobo(win(4.0, 5.0), win(4.0, 5.0), y, block),
             "win_4.5-6.0": lobo(win(4.5, 6.0), win(4.5, 6.0), y, block)}
    if onsets is not None:
        on = onsets[onsets.participant == path.stem].sort_values("trial").onset_s.values
        preds["speech_excl"] = lobo(s, s, np.where(on < 6.2, -1, y), block)

    sil = cut(d["X"], t, 4.0, 6.0)
    cache = {}

    def subspace(prep, tr):
        key = hash(tr.tobytes())
        if key not in cache:
            Xo, ko = prep.transform(overt[tr])
            Xs, ks = prep.transform(sil[tr])
            asp = ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs[ks])
            _, W = ar._geig(ar._mean_cov(Xo[ko]), ar._mean_cov(Xs[ks]))
            cache[key] = (asp, W)
        return cache[key]

    def artic_only(prep, tr):
        asp, W = subspace(prep, tr)
        return W[:, :max(asp.k, 1)].T

    def artic_removed(prep, tr):
        return subspace(prep, tr)[0].projector

    def random_only(i):
        def fit(prep, tr):
            asp, W = subspace(prep, tr)
            q, _ = np.linalg.qr(np.random.RandomState(i * 7919 + hash(tr.tobytes()) % 7919)
                                .standard_normal((W.shape[0], max(asp.k, 1))))
            return q.T
        return fit

    preds["c4_articulation_only"] = lobo(s, s, y, block, artic_only)
    preds["c4_articulation_removed"] = lobo(s, s, y, block, artic_removed)
    for i in range(N_DRAWS):
        rng = np.random.RandomState(1000 + i)
        ph = from_broad(V.phase_randomise(sil, rng))
        preds[f"c3_phase_d{i}"] = lobo(ph, ph, y, block)
        g = from_broad(V.gaussian_like(sil, rng))
        preds[f"c3_gauss_d{i}"] = lobo(g, g, y, block)
        preds[f"c4_random_d{i}"] = lobo(s, s, y, block, random_only(i))
    for k, v in preds.items():
        np.save(out / f"checks_{decoder}_{k}_{path.stem}.npy", v)
    print(f"{path.stem} {decoder}: done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onsets", type=Path)
    ap.add_argument("--preds", type=Path, default=Path("results/preds_robust"))
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--decoders", nargs="+", default=list(FILTERS))
    ap.add_argument("--subjects", nargs="+", help="participant IDs (default: all)")
    a = ap.parse_args()
    a.preds.mkdir(parents=True, exist_ok=True)
    onsets = pd.read_csv(a.onsets) if a.onsets else None
    paths = [p for p in sorted(a.epochs.glob("sub-*.npz")) if not a.subjects or p.stem[4:] in a.subjects]
    Parallel(n_jobs=a.jobs)(delayed(run)(p, dec, onsets, a.preds) for dec in a.decoders for p in paths)


if __name__ == "__main__":
    main()
