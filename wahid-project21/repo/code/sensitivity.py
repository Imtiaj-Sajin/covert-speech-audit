"""Sensitivity of the silent-naming analysis: smallest planted object code the pipeline detects.

For each participant and leave-one-block-out fold, the object-specific part of the picture-step
response (class mean minus grand mean of the 0-2 s picture window) is estimated on the training
blocks only, scaled by alpha, and added to every silent-naming trial of that object (training and
held-out). The unchanged classical pipeline (fold-wise preprocessing, 100 ms bins, shrinkage LDA)
then decodes the silent window. alpha = 1 plants a code as strong as the picture response itself;
alpha = 0 is the real data. --amp-sd and --lat-ms make the planted code vary from trial to trial. The smallest alpha detected at the group level bounds the size of a
silent-naming code that the analysis could have missed.

    python code/sensitivity.py derivatives/epochs --out results/sensitivity.csv
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

ALPHAS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
SFREQ = 200.0


def shifted(t, k):
    """Template shifted by k samples along time, zero-filled (no wrap-around)."""
    out = np.zeros_like(t)
    if k > 0:
        out[..., k:] = t[..., :-k]
    elif k < 0:
        out[..., :k] = t[..., -k:]
    else:
        out[:] = t
    return out


def lda_fold(Ftr, ytr, Fte):
    """The unchanged classical decoder: (trials, channels, bins) to predicted classes."""
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return clf.fit(Ftr.reshape(len(Ftr), -1), ytr).predict(Fte.reshape(len(Fte), -1))


def run(path, alpha, amp_sd=0.0, lat_ms=0.0, seed=0, single_trial=False, decoder=lda_fold):
    d = folds.load(path)
    y, block = d["y"], d["block"]
    Xs = folds.window(d["X"], d["times"], "silent")
    Xp = folds.window(d["X"], d["times"], "picture")
    n = min(Xs.shape[-1], Xp.shape[-1])
    Xs, Xp = Xs[..., :n], Xp[..., :n]
    pred = np.full_like(y, -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        grand = Xp[tr].mean(0)
        template = {c: Xp[tr & (y == c)].mean(0) - grand for c in np.unique(y)}  # training blocks only
        Xi = Xs.astype(np.float32).copy()
        rng = np.random.RandomState(seed + int(b))
        lat = int(round(lat_ms / 1000 * SFREQ))
        for i in range(len(y)):  # trial-wise amplitude and latency variability (0 = identical code)
            amp = max(0.0, 1 + amp_sd * rng.randn()) if amp_sd else 1.0
            k = rng.randint(-lat, lat + 1) if lat else 0
            if single_trial:  # a real picture response of another trial of the same object, drawn from the
                # same side of the split (training or held-out) so that no planted pattern is shared across it
                side = te if te[i] else tr
                pool = np.flatnonzero(side & (y == y[i]))
                j = rng.choice(pool[pool != i])
                Xi[i] += alpha * amp * shifted(Xp[j] - grand, k)
            else:
                Xi[i] += alpha * amp * shifted(template[y[i]], k)
        prep = folds.FoldPrep().fit(Xi[tr])
        Xtr, ktr = prep.transform(Xi[tr])
        Xte, kte = prep.transform(Xi[te])
        p = np.full(te.sum(), -1)
        p[kte] = decoder(folds.bin_time(Xtr[ktr], SFREQ), y[tr][ktr], folds.bin_time(Xte[kte], SFREQ))
        pred[te] = p
    ok = pred >= 0
    return dict(participant=path.stem, alpha=alpha, amp_sd=amp_sd, lat_ms=lat_ms, single_trial=single_trial, balanced_acc=balanced_accuracy_score(y[ok], pred[ok]),
                n_kept=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/sensitivity.csv"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--amp-sd", type=float, default=0.0, help="trial-wise amplitude SD (fraction)")
    ap.add_argument("--lat-ms", type=float, default=0.0, help="trial-wise latency jitter, uniform +-ms")
    ap.add_argument("--single-trial", action="store_true",
                    help="plant single-trial picture responses of other training trials (realistic noise)")
    a = ap.parse_args()
    paths = sorted(a.epochs.glob("sub-*.npz"))
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(p, al, a.amp_sd, a.lat_ms, 0, a.single_trial) for p in paths for al in ALPHAS)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    chance = 1 / 6
    for al, g in df.groupby("alpha"):
        x = 100 * (g.balanced_acc - chance)
        p = wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0
        print(f"alpha={al:<5} mean={100 * g.balanced_acc.mean():5.1f}%  min={100 * g.balanced_acc.min():5.1f}  "
              f"max={100 * g.balanced_acc.max():5.1f}  group p={p:.4f}", flush=True)


if __name__ == "__main__":
    main()
