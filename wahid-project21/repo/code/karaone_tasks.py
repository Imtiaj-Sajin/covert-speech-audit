"""The five binary KaraOne tasks of Zhao & Rudzicz (2015), under the published protocols and ours.

Tasks (src/getClasses.m of the dataset): C/V (vowel-only prompt vs consonant), +-nasal, +-bilabial,
+-/iy/, +-/uw/. Each is unbalanced: the majority class is 81.8, 63.6, 63.6, 63.6 and 90.9% of
prompts. Prompts were presented in two sections (phonemes first, then words), so several tasks are
also confounded with the time of recording.

For each task and window (imagined speech 0-5 s; rest -7 to -2 s, before the prompt, no speech):
  majority        accuracy of always predicting the majority class (the floor for plain accuracy)
  random, acc     trials of all participants pooled and split at random 80/20 (ten repetitions),
                  plain accuracy, as in Saha et al. (2019); features: channel covariance (upper
                  triangle, as their input) with logistic regression
  random, bacc    the same predictions scored by balanced accuracy (chance 50%)
  loso            leave one participant out (Zhao & Rudzicz, 2015), plain and balanced accuracy
  block, bacc     within participant, leave-one-block-out (blocks contiguous within each section),
                  balanced accuracy, permutation p against fixed predictions
Also the section (phoneme vs word prompt) is decoded from the rest window, a direct test of drift.

    python code/karaone_tasks.py G:/ci_data/karaone_deriv/karaone --out results/karaone_tasks.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folds
from audit import crop

# getClasses.m: [C/V, nasal, bilabial, iy, uw] per prompt
CLASSES = {"/iy/": [0, 0, 0, 1, 0], "/uw/": [0, 0, 0, 0, 1], "/m/": [1, 1, 1, 0, 0], "/n/": [1, 1, 0, 0, 0],
           "/piy/": [1, 0, 1, 1, 0], "/tiy/": [1, 0, 0, 1, 0], "/diy/": [1, 0, 0, 1, 0], "gnaw": [1, 1, 0, 0, 0],
           "knew": [1, 1, 0, 0, 0], "pat": [1, 0, 1, 0, 0], "pot": [1, 0, 1, 0, 0]}
TASKS = ["C/V", "nasal", "bilabial", "iy", "uw"]
WINDOWS = {"imagined": (0.0, 5.0), "rest": (-7.0, -2.0)}
N_PERM = 1000


def cov_features(X):
    Xc = X - X.mean(-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Xc, Xc) / X.shape[-1]
    iu = np.triu_indices(X.shape[1])
    return C[:, iu[0], iu[1]]


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))


def load_all(data, win):
    F, Y, S, B, P = [], [], [], [], []
    for p in sorted(data.glob("sub-*.npz")):
        d = folds.load(p)
        names = d["labels"][d["y"]]
        Xw = crop(d["X"], d["times"], win)
        F.append(cov_features(Xw.astype(np.float64)))
        Y.append(np.array([CLASSES[n] for n in names]))
        S.append(np.array([not n.startswith("/") for n in names], int))
        B.append(d["block"]); P.append(np.full(len(names), p.stem))
    return F, Y, S, B, P


def block_split(F, y, block, group, seed):
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        te = block == b
        if len(np.unique(y[~te])) < 2:
            continue
        pred[te] = clf().fit(F[~te], y[~te]).predict(F[te])
    ok = pred >= 0
    acc = balanced_accuracy_score(y[ok], pred[ok])
    rng = np.random.RandomState(seed)
    null = []
    for _ in range(N_PERM):
        yp = y.copy()
        for g in np.unique(group):  # permuted within block x section
            i = np.flatnonzero(group == g)
            yp[i] = y[i][rng.permutation(len(i))]
        null.append(balanced_accuracy_score(yp[ok], pred[ok]))
    return acc, np.array(null)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/karaone_tasks.csv"))
    a = ap.parse_args()
    rows = []
    for wname, win in WINDOWS.items():
        F, Y, S, B, P = load_all(a.data, win)
        Fa, Ya, Sa = np.concatenate(F), np.concatenate(Y), np.concatenate(S)
        targets = [(t, Ya[:, i], [y[:, i] for y in Y]) for i, t in enumerate(TASKS)]
        if wname == "rest":
            targets.append(("section", Sa, S))
        for task, ya, yper in targets:
            maj = max(ya.mean(), 1 - ya.mean())
            rng = np.random.RandomState(0)
            accs, baccs = [], []
            for r in range(10):
                te = rng.rand(len(ya)) < 0.2
                pr = clf().fit(Fa[~te], ya[~te]).predict(Fa[te])
                accs.append(accuracy_score(ya[te], pr)); baccs.append(balanced_accuracy_score(ya[te], pr))
            # leave one participant out, as in Zhao & Rudzicz (2015): train on all other participants
            Pa = np.concatenate(P)
            lp = np.empty(len(ya), int)
            for s in np.unique(Pa):
                te = Pa == s
                lp[te] = clf().fit(Fa[~te], ya[~te]).predict(Fa[te])
            loso_acc = np.mean([accuracy_score(ya[Pa == s], lp[Pa == s]) for s in np.unique(Pa)])
            loso_bacc = np.mean([balanced_accuracy_score(ya[Pa == s], lp[Pa == s]) for s in np.unique(Pa)])
            per = [block_split(f, y, b, b * 10 + s, i) for i, (f, y, b, s) in enumerate(zip(F, yper, B, S))]
            pacc = np.array([x[0] for x in per])
            gnull = np.mean([x[1] for x in per], 0)
            rows.append(dict(window=wname, task=task, majority=100 * maj,
                             random_acc=100 * np.mean(accs), random_bacc=100 * np.mean(baccs),
                             loso_acc=100 * loso_acc, loso_bacc=100 * loso_bacc,
                             block_bacc=100 * pacc.mean(), block_n_sig=int(sum((1 + np.sum(x[1] >= x[0])) / (1 + N_PERM) < 0.05 for x in per)),
                             block_p_perm=(1 + np.sum(gnull >= pacc.mean())) / (1 + N_PERM),
                             block_p_wilcoxon=wilcoxon(pacc - 0.5, alternative="greater").pvalue, n=len(per)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
