"""Our pipeline components in front of the base study's linear SVM (model upgrade, step 1b).

Same classifier as the base pipeline (standardisation + linear SVM, C=1) on all channels from
200-400 ms after step onset, leave-one-block-out, three variants on the same folds:
  single   the target participant's training blocks, robust scaling only
  aligned  the same, with bad channels zeroed and Euclidean alignment fitted on the training blocks
  joint    aligned training blocks of the target plus every trial of the other six participants
           (each aligned with its own data); the held-out block is never used for fitting

    python code/joint_linear.py derivatives/epochs --window picture --out results/joint_linear_picture.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import folds
from pooled import prepare

SF = 200.0
STEP = {"picture": 0.0, "action": 2.0, "silent": 4.0, "overt": 6.0}


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))


def feats(X):
    return X.reshape(len(X), -1)


def run_target(p, data, win, out_dir, tag):
    Y = {k: d["y"] - d["y"].min() for k, d in data.items()}
    others = [n for n in data if n != p]
    Xo = []
    for q in others:
        Xq, keep = prepare(win[q], np.ones(len(Y[q]), bool))
        Xo.append((feats(Xq[keep]), Y[q][keep]))
    Fo, yo = np.concatenate([a for a, _ in Xo]), np.concatenate([b for _, b in Xo])
    d = data[p]
    pred = {k: np.full(len(Y[p]), -1) for k in ("single", "aligned", "joint")}
    for b in np.unique(d["block"]):
        te = d["block"] == b
        prep = folds.FoldPrep().fit(win[p][~te])
        Xs, ks = prep.transform(win[p])
        trs, tes = ~te & ks, te & ks
        pred["single"][tes] = svm().fit(feats(Xs[trs]), Y[p][trs]).predict(feats(Xs[tes]))
        Xa, ka = prepare(win[p], ~te)
        tra, tea = ~te & ka, te & ka
        pred["aligned"][tea] = svm().fit(feats(Xa[tra]), Y[p][tra]).predict(feats(Xa[tea]))
        F = np.concatenate([Fo, feats(Xa[tra])])
        yy = np.concatenate([yo, Y[p][tra]])
        pred["joint"][tea] = svm().fit(F, yy).predict(feats(Xa[tea]))
    rows = []
    for k, pr in pred.items():
        ok = pr >= 0
        np.save(out_dir / f"joint_linear_{tag}_{k}_{p}.npy", pr)
        rows.append(dict(participant=p, variant=k, balanced_acc=balanced_accuracy_score(Y[p][ok], pr[ok])))
    print(p, [(r["variant"], round(100 * r["balanced_acc"], 1)) for r in rows], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--window", default="picture", choices=list(STEP))
    ap.add_argument("--t", type=float, nargs=2, default=[0.2, 0.4], help="seconds after step onset")
    ap.add_argument("--out", type=Path, default=Path("results/joint_linear.csv"))
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    data = {p.stem: folds.load(p) for p in sorted(a.epochs.glob("sub-*.npz"))}
    t0 = STEP[a.window]
    win = {k: d["X"][..., (d["times"] >= t0 + a.t[0] - 1e-9) & (d["times"] < t0 + a.t[1] - 1e-9)]
           for k, d in data.items()}
    tag = f"{a.window}_{a.t[0]:.2f}-{a.t[1]:.2f}"
    rows = Parallel(n_jobs=a.jobs)(delayed(run_target)(p, data, win, Path("results/preds"), tag) for p in data)
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(a.out, index=False)
    print((100 * df.groupby("variant").balanced_acc.mean()).round(1).to_string())


if __name__ == "__main__":
    main()
