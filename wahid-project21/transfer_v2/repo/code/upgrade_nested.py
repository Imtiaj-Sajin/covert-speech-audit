"""Aligned decoder with the variant chosen inside the training blocks (model upgrade, step 2).

For each held-out block, every variant of code/upgrade_screen.py (fixed before any result was seen)
is scored by leave-one-block-out over the training blocks only, with scaling, bad channels and
alignment refitted in every inner fold; the best variant is refitted on all training blocks and
scores the held-out block once. The held-out block never influences the choice, so the accuracy is
not inflated by selecting among variants.

    python code/upgrade_nested.py derivatives/epochs --window picture --out results/upgrade_nested_picture.csv
    python code/upgrade_nested.py derivatives/nieto --onset 1.5 --tag nieto_inner --out results/upgrade_nested_nieto_inner.csv
    python code/upgrade_nested.py derivatives/megnist --onset 0.0 --tag megnist --out results/upgrade_nested_megnist.csv
    python code/upgrade_nested.py G:/ci_data/chisco_deriv/chisco --onset 0.0 --labels length --tag chisco_length --out results/upgrade_nested_chisco_length.csv
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

import folds
from pooled import prepare
from upgrade_screen import STEP, VARIANTS, ensemble_predict, features


def fit_predict(Xa, y, tr, te, times, name, n_ch):
    t0, t1, width, clf = VARIANTS[name]
    F = features(Xa, times, t0, t1, width)
    if clf == "ensemble":
        return ensemble_predict(F[tr], y[tr], F[te], n_ch)
    return clf().fit(F[tr], y[tr]).predict(F[te])


def outer_fold(X, y, block, b, times, names):
    train_blocks = [c for c in np.unique(block) if c != b]
    inner = {n: [] for n in names}
    for c in train_blocks:
        fit_mask = (block != b) & (block != c)
        Xa, keep = prepare(X, fit_mask)
        tr, te = fit_mask & keep, (block == c) & keep
        if te.sum() < 5 or tr.sum() < 20:  # e.g. a session rejected by thresholds fitted on one other session
            continue
        for n in names:
            inner[n].append(balanced_accuracy_score(y[te], fit_predict(Xa, y, tr, te, times, n, X.shape[1])))
    best = max(names, key=lambda n: np.mean(inner[n])) if inner[names[0]] else names[0]
    Xa, keep = prepare(X, block != b)
    tr, te = (block != b) & keep, (block == b) & keep
    return te, fit_predict(Xa, y, tr, te, times, best, X.shape[1]), best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--window", default="picture", choices=list(STEP))
    ap.add_argument("--out", type=Path, default=Path("results/upgrade_nested.csv"))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--onset", type=float, help="step onset in s (external data; overrides --window)")
    ap.add_argument("--tag", help="name used for prediction files (default: the window)")
    ap.add_argument("--labels", choices=["length"],
                    help="length: Chisco sentence length in tertiles (code/chisco_length.py) instead of y")
    a = ap.parse_args()
    onset = STEP[a.window] if a.onset is None else a.onset
    tag = a.tag or a.window
    names = list(VARIANTS)
    rows = []
    for p in sorted(a.epochs.glob("sub-*.npz")):
        d = folds.load(p)
        y = d["y"] - d["y"].min()
        if a.labels == "length":
            from searchlight import length_labels
            y = length_labels(d)
        sel = (d["times"] >= onset - 1e-9) & (d["times"] < onset + 1.0 - 1e-9)
        X, times = d["X"][..., sel], d["times"][sel] - onset
        res = Parallel(n_jobs=a.jobs)(delayed(outer_fold)(X, y, d["block"], b, times, names)
                                      for b in np.unique(d["block"]))
        pred = np.full(len(y), -1)
        for te, pr, _ in res:
            pred[te] = pr
        np.save(Path("results/preds") / f"upgrade_nested_{tag}_{p.stem}.npy", pred)
        ok = pred >= 0
        chosen = Counter(r[2] for r in res)
        rows.append(dict(participant=p.stem, balanced_acc=balanced_accuracy_score(y[ok], pred[ok]),
                         chosen=";".join(f"{k}:{v}" for k, v in chosen.most_common())))
        print(p.stem, round(100 * rows[-1]["balanced_acc"], 1), rows[-1]["chosen"], flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print("mean", round(100 * pd.DataFrame(rows).balanced_acc.mean(), 1))


if __name__ == "__main__":
    main()
