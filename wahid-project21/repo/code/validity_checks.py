"""Validity checks C2-C4 and the temporal generalisation analysis (v6, Sections III-F and III-G).

All decoders are shrinkage LDA on 100 ms bins, leave-one-block-out, preprocessing fitted on
training blocks only.

  tg        temporal generalisation: train on a 500 ms window (100 ms steps across the trial),
            test at every other window -> (train time x test time) matrix per participant
  transfer  C2: train on picture / action / overt windows, test on the silent window;
            silent decoding in its last second only
  noise     C3: decoders trained and tested on Gaussian noise with the data's sensor covariance,
            and on phase-randomised surrogates (spectra and covariance preserved)
  artic     C4: objects decoded from the articulation components alone (silent window)

Usage:
    python code/validity_checks.py derivatives/epochs --out results/checks
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import articulation as ar
import folds

SFREQ = 200.0
TG_WIN, TG_STEP = 0.5, 0.1


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def feats(X):
    return folds.bin_time(X, SFREQ).reshape(len(X), -1)


def cut(X, times, t0, t1):
    sel = (times >= t0) & (times < t1)
    return X[..., sel]


def phase_randomise(X, rng):
    """Same random phases for all channels of a trial: keeps spectra and cross-channel covariance."""
    F = np.fft.rfft(X, axis=-1)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, (X.shape[0], 1, F.shape[-1])))
    phases[..., 0] = 1
    return np.fft.irfft(F * phases, n=X.shape[-1], axis=-1).astype(np.float32)


def gaussian_like(X, rng):
    """Gaussian noise with the sensor covariance of the data."""
    C = np.cov(X.transpose(1, 0, 2).reshape(X.shape[1], -1))
    L = np.linalg.cholesky(C + 1e-6 * np.trace(C) / len(C) * np.eye(len(C)))
    Z = rng.standard_normal((X.shape[0], X.shape[2], X.shape[1]))
    return (Z @ L.T).transpose(0, 2, 1).astype(np.float32)


def lobo(train_X, test_X, y, block):
    """Leave-one-block-out with FoldPrep fitted on training blocks of train_X."""
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(train_X[tr])
        Xtr, ktr = prep.transform(train_X[tr])
        Xte, kte = prep.transform(test_X[te])
        clf = lda().fit(feats(Xtr[ktr]), y[tr][ktr])
        p = np.full(te.sum(), -1)
        p[kte] = clf.predict(feats(Xte[kte]))
        pred[te] = p
    ok = pred >= 0
    return balanced_accuracy_score(y[ok], pred[ok])


def temporal_generalisation(d):
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    starts = np.arange(-0.5, 8.0 - TG_WIN + 1e-9, TG_STEP)
    W = [cut(X, times, s, s + TG_WIN) for s in starts]
    M = np.zeros((len(starts), len(starts)))
    K = np.zeros_like(M)
    for b in np.unique(block):
        tr, te = block != b, block == b
        for i, Wi in enumerate(W):
            prep = folds.FoldPrep().fit(Wi[tr])
            Xtr, ktr = prep.transform(Wi[tr])
            clf = lda().fit(feats(Xtr[ktr]), y[tr][ktr])
            for j, Wj in enumerate(W):
                Xte, kte = prep.transform(Wj[te])
                M[i, j] += np.sum(clf.predict(feats(Xte[kte])) == y[te][kte])
                K[i, j] += kte.sum()
    return starts, M / K  # accuracy over kept (non-rejected) test trials


def run(path, out):
    d = folds.load(path)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    win = {n: folds.window(X, times, n) for n in ("picture", "action", "silent", "overt")}
    rng = np.random.RandomState(0)
    rows = dict(participant=path.stem)

    # C2: transfer to the silent window, and silent decoding late in its window
    for src in ("picture", "action", "overt"):
        rows[f"transfer_{src}_to_silent"] = lobo(win[src], win["silent"], y, block)
    rows["silent_same"] = lobo(win["silent"], win["silent"], y, block)
    rows["silent_last_second"] = lobo(cut(X, times, 5.0, 6.0), cut(X, times, 5.0, 6.0), y, block)

    # C3: noise inputs
    rows["noise_gaussian"] = lobo(*(2 * [gaussian_like(win["silent"], rng)]), y, block)
    pr = phase_randomise(win["silent"], rng)
    rows["noise_phase_random"] = lobo(pr, pr, y, block)

    # C4: articulation components only
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(win["silent"][tr])
        Xo, ko = prep.transform(win["overt"][tr])
        Xs, ks = prep.transform(win["silent"][tr])
        asp = ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs[ks])
        Xte, kte = prep.transform(win["silent"][te])
        # articulation components; if none pass the permutation threshold, use the strongest one
        W = asp.filters if asp.k else _top_filter(Xo[ko], Xs[ks])
        ctr = np.einsum("ck,nct->nkt", W, Xs[ks])
        cte = np.einsum("ck,nct->nkt", W, Xte[kte])
        p = np.full(te.sum(), -1)
        p[kte] = lda().fit(feats(ctr), y[tr][ks]).predict(feats(cte))
        pred[te] = p
    ok = pred >= 0
    rows["artic_components_only"] = balanced_accuracy_score(y[ok], pred[ok])

    starts, M = temporal_generalisation(d)
    np.save(out / f"tg_{path.stem}.npy", M)
    np.save(out / "tg_starts.npy", starts)
    return rows


def _top_filter(X_overt, X_ref):
    C_o, C_b = ar._mean_cov(X_overt), ar._mean_cov(X_ref)
    _, W = ar._geig(C_o, C_b)
    return W[:, :1]


def tg_only(path, out):
    starts, M = temporal_generalisation(folds.load(path))
    np.save(out / f"tg_{path.stem}.npy", M)
    np.save(out / "tg_starts.npy", starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/checks"))
    parser.add_argument("--tg-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tg_only:
        Parallel(n_jobs=7)(delayed(tg_only)(p, args.out) for p in sorted(args.epochs.glob("sub-*.npz")))
        return
    rows = Parallel(n_jobs=7)(delayed(run)(p, args.out)
                              for p in sorted(args.epochs.glob("sub-*.npz")))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "checks.csv", index=False)
    print(df.set_index("participant").round(3).T.to_string())
    print(df.drop(columns="participant").mean().round(3).to_string())


if __name__ == "__main__":
    main()
