"""Split S3: leave-one-participant-out with a one-block calibration (v6, Section III-F).

For each held-out participant, training uses all trials of the other six plus the held-out
participant's first block; testing uses the held-out participant's remaining blocks.
Each participant is whitened by its own mean sensor covariance (Euclidean alignment), estimated
for the held-out participant from the calibration block only. Channels must be good in every
participant, judged on training data only (all trials of the others, the calibration block of the
held-out participant), and trials are rejected by the peak-to-peak rule fitted on the same data.
Classifier: shrinkage LDA on 100 ms bins.

Usage:
    python code/s3_lopo.py derivatives/epochs --out results/s3_lda.csv
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

SFREQ = 200.0


def aligned(X, ref_mask):
    """Robust-scale and whiten with the mean covariance of the reference trials."""
    R = X[ref_mask].astype(np.float64)
    center = np.median(R, axis=(0, 2))[None, :, None]
    q75, q25 = np.percentile(R, [75, 25], axis=(0, 2))
    Xs = (X - center) / (q75 - q25)[None, :, None]
    C = np.mean([x @ x.T / x.shape[1] for x in Xs[ref_mask]], axis=0)
    W = np.real(fractional_matrix_power(C + 1e-6 * np.trace(C) / len(C) * np.eye(len(C)), -0.5))
    return np.einsum("cd,ndt->nct", W, Xs).astype(np.float32)


def _keep(prep, X, good):
    """Peak-to-peak rule of a FoldPrep, on the channels good in every participant."""
    sel = good[prep.good]
    Xs = prep._scale(X[:, prep.good])[:, sel]
    return prep._ptp(Xs) <= prep.threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/s3_lda.csv"))
    args = parser.parse_args()
    data = {p.stem: folds.load(p) for p in sorted(args.epochs.glob("sub-*.npz"))}

    rows = []
    for window in ("picture", "action", "silent", "overt"):
        for held in data:
            first = data[held]["block"] == data[held]["block"].min()
            ref = {s: first if s == held else np.ones(len(d["y"]), bool) for s, d in data.items()}
            # channels good in every participant, and rejection thresholds, from training data only
            win = {s: folds.window(d["X"], d["times"], window) for s, d in data.items()}
            prep = {s: folds.FoldPrep().fit(win[s][ref[s]]) for s in data}
            good = np.logical_and.reduce([prep[s].good for s in data])
            Xtr, ytr = [], []
            for s, d in data.items():
                keep = _keep(prep[s], win[s], good)
                A = aligned(win[s][:, good], ref[s] & keep)
                use = ref[s] & keep
                Xtr.append(folds.bin_time(A[use], SFREQ).reshape(use.sum(), -1))
                ytr.append(d["y"][use])
                if s == held:
                    test = ~first & keep
                    Xte = folds.bin_time(A[test], SFREQ).reshape(test.sum(), -1)
                    yte = d["y"][test]
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(np.concatenate(Xtr), np.concatenate(ytr))
            ba = balanced_accuracy_score(yte, clf.predict(Xte))
            rows.append(dict(participant=held, window=window, balanced_acc=ba))
            print(f"{window:8s} {held} BA={ba:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("window").balanced_acc.mean().round(3).to_string())


if __name__ == "__main__":
    main()
