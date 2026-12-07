"""Screen of stronger linear decoders after Euclidean alignment (model upgrade, step 2).

Every variant uses the same leave-one-block-out folds; scaling, bad channels and alignment are
fitted on the training blocks only (pooled.prepare). Variants differ in the time window, the
feature (raw samples or bin means) and the classifier. Selection among variants on these held-out
accuracies is optimistic; code/upgrade_nested.py picks the variant inside the training blocks.

    python code/upgrade_screen.py derivatives/epochs --window picture --out results/upgrade_screen_picture.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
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


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))


# name -> (t0, t1 in s after step onset, bin width in s or None for raw samples, classifier)
VARIANTS = {
    "svm_raw_0.20-0.40": (0.20, 0.40, None, svm),
    "svm_raw_0.10-0.50": (0.10, 0.50, None, svm),
    "svm_raw_0.05-0.75": (0.05, 0.75, None, svm),
    "svm_bin25_0.05-0.75": (0.05, 0.75, 0.025, svm),
    "lda_bin25_0.05-0.75": (0.05, 0.75, 0.025, lda),
    "lda_bin50_0.05-0.75": (0.05, 0.75, 0.050, lda),
    "lda_bin50_0.05-1.00": (0.05, 1.00, 0.050, lda),
    "logreg_bin25_0.05-0.75": (0.05, 0.75, 0.025, logreg),
    "ens_lda_bin50_0.05-0.75": (0.05, 0.75, 0.050, "ensemble"),
}


def features(X, times, t0, t1, width):
    sel = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    W = X[..., sel]
    if width is None:
        return W.reshape(len(W), -1)
    n = int(round(width * SF))
    k = W.shape[-1] // n
    return W[..., :k * n].reshape(*W.shape[:2], k, n).mean(-1).reshape(len(W), -1)


def ensemble_predict(Xtr, ytr, Xte, n_ch):
    """One shrinkage LDA per time bin, posterior log-probabilities summed over bins."""
    Atr, Ate = Xtr.reshape(len(Xtr), n_ch, -1), Xte.reshape(len(Xte), n_ch, -1)
    logp = 0
    for t in range(Atr.shape[-1]):
        m = lda().fit(Atr[..., t], ytr)
        logp = logp + m.predict_log_proba(Ate[..., t])
    return m.classes_[np.argmax(logp, 1)]


def fold(X, y, block, b, times, names):
    te = block == b
    Xa, keep = prepare(X, ~te)
    tr, tes = ~te & keep, te & keep
    out = {}
    for name in names:
        t0, t1, width, clf = VARIANTS[name]
        F = features(Xa, times, t0, t1, width)
        if clf == "ensemble":
            out[name] = (tes, ensemble_predict(F[tr], y[tr], F[tes], X.shape[1]))
        else:
            out[name] = (tes, clf().fit(F[tr], y[tr]).predict(F[tes]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--window", default="picture", choices=list(STEP))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--out", type=Path, default=Path("results/upgrade_screen.csv"))
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    rows = []
    for p in sorted(a.epochs.glob("sub-*.npz")):
        d = folds.load(p)
        y = d["y"] - d["y"].min()
        # the step's own 1 s after onset, so that alignment and rejection see only this step
        sel = (d["times"] >= STEP[a.window] - 1e-9) & (d["times"] < STEP[a.window] + 1.0 - 1e-9)
        X, times = d["X"][..., sel], d["times"][sel] - STEP[a.window]
        res = Parallel(n_jobs=a.jobs)(delayed(fold)(X, y, d["block"], b, times, a.variants)
                                      for b in np.unique(d["block"]))
        for name in a.variants:
            pred = np.full(len(y), -1)
            for r in res:
                tes, pr = r[name]
                pred[tes] = pr
            np.save(Path("results/preds") / f"upgrade_{a.window}_{name}_{p.stem}.npy", pred)
            ok = pred >= 0
            rows.append(dict(participant=p.stem, variant=name,
                             balanced_acc=balanced_accuracy_score(y[ok], pred[ok])))
        print(p.stem, {r["variant"]: round(100 * r["balanced_acc"], 1) for r in rows if r["participant"] == p.stem},
              flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    print((100 * df.groupby("variant").balanced_acc.mean()).round(1).sort_values().to_string())


if __name__ == "__main__":
    main()
