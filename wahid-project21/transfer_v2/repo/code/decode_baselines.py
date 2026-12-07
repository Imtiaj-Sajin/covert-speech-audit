"""Shrinkage-LDA baseline for every trial step under leave-one-block-out (split S2).

For each participant and window (picture, action, silent, overt, baseline):
  fold-wise preprocessing (folds.FoldPrep) fitted on training blocks;
  features = 100 ms time bins x good channels; shrinkage LDA (Ledoit-Wolf).
Chance: labels permuted within blocks of the training data (v6, Section III-F).

Usage:
    python code/decode_baselines.py derivatives/epochs --out results/lda_s2.csv --perm 200
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score

import folds

SFREQ = 200.0
N_JOBS = int(os.environ.get("N_JOBS", 24))  # lower for large datasets (memory)
SEED = 0


def permute_within(y, groups, rng):
    y = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        y[idx] = rng.permutation(y[idx])
    return y


def fold_features(Xw, block):
    """Label-independent part of each leave-one-block-out fold, computed once."""
    out = []
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(Xw[tr])
        Xtr, ktr = prep.transform(Xw[tr])
        Xte, kte = prep.transform(Xw[te])
        out.append((tr, te, ktr, kte,
                    folds.bin_time(Xtr[ktr], SFREQ).reshape(ktr.sum(), -1),
                    folds.bin_time(Xte[kte], SFREQ).reshape(kte.sum(), -1)))
    return out


def lobo_predict(fold_list, y, block, rng=None):
    """Leave-one-block-out predictions; trials rejected in a test fold get label -1."""
    pred = np.full_like(y, -1)
    for tr, te, ktr, kte, Ftr, Fte in fold_list:
        ytr = y[tr] if rng is None else permute_within(y[tr], block[tr], rng)
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ftr, ytr[ktr])
        p = np.full(te.sum(), -1)
        p[kte] = clf.predict(Fte)
        pred[te] = p
    return pred


def score(y, pred):
    ok = pred >= 0
    return balanced_accuracy_score(y[ok], pred[ok]), f1_score(y[ok], pred[ok], average="macro"), ok


def null_score(fold_list, y, block, seed):
    return score(y, lobo_predict(fold_list, y, block, np.random.RandomState(seed)))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/lda_s2.csv"))
    parser.add_argument("--perm", type=int, default=200)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.epochs.glob("sub-*.npz")):
        d = folds.load(path)
        sub = path.stem
        if "win_names" in d:  # dataset-specific windows (external validation datasets)
            folds.WINDOWS.clear()
            folds.WINDOWS.update({str(n): tuple(v) for n, v in zip(d["win_names"], d["win_bounds"])})
        for name in list(folds.WINDOWS):
            fl = fold_features(folds.window(d["X"], d["times"], name), d["block"])
            pred = lobo_predict(fl, d["y"], d["block"])
            ba, f1, ok = score(d["y"], pred)
            (args.out.parent / "preds").mkdir(exist_ok=True)
            np.save(args.out.parent / "preds" / f"lda_{name}_{sub}.npy", pred)
            seeds = np.random.RandomState(SEED).randint(0, 2**31 - 1, args.perm)
            null = Parallel(n_jobs=N_JOBS)(
                delayed(null_score)(fl, d["y"], d["block"], s) for s in seeds)
            null = null if len(null) else [np.nan]
            p = (1 + np.sum(np.array(null) >= ba)) / (1 + len(null))
            rows.append(dict(participant=sub, window=name, n_trials=len(d["y"]),
                             n_kept=int(ok.sum()), balanced_acc=ba, macro_f1=f1,
                             chance_mean=np.mean(null), chance_95=np.percentile(null, 95), p=p))
            print(f"{sub} {name:8s} BA={ba:.3f} F1={f1:.3f} kept={ok.sum()}/{len(ok)} "
                  f"chance95={rows[-1]['chance_95']:.3f} p={p:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
