"""Decoder benchmark: classical and Riemannian baselines (docs/benchmark_plan.md, models 1).

Same held-out blocks, preprocessing (folds.FoldPrep fitted on the training blocks, no alignment) and
scoring (kept trials of the held-out block) as code/benchmark_run.py. No validation block is needed:
the estimators have no epochs; shrinkage and regularisation use their defaults.

    python code/benchmark_classical.py derivatives/epochs --onset 0 --full 0,2 --tag meg_picture
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import folds

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
FB = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]
MEMORY = ("MemoryError", "out of memory", "paging file", "CUBLAS_STATUS", "AcceleratorError")  # resources, not the model


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def logreg():
    return LogisticRegression(C=1.0, max_iter=2000)


def bins(X, sf):
    return folds.bin_time(X, sf).reshape(len(X), -1)


def bandpass(X, sf, lo, hi):
    sos = butter(4, [lo, min(hi, 0.45 * sf)], btype="band", fs=sf, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def logpower(X, sf):
    return np.concatenate([np.log(bandpass(X, sf, lo, hi).var(-1) + 1e-8) for lo, hi in BANDS], axis=1)


MODELS = {
    "LDA (100 ms bins)": lambda sf: ("bins", make_pipeline(lda())),
    "LDA (log band power)": lambda sf: ("power", make_pipeline(StandardScaler(), lda())),
    "Linear SVM (100 ms bins)": lambda sf: ("bins", make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000))),
    "Logistic regression (100 ms bins)": lambda sf: ("bins", make_pipeline(StandardScaler(), logreg())),
    "xDAWN + tangent space": lambda sf: ("raw", make_pipeline(XdawnCovariances(nfilter=4, estimator="oas"),
                                                              TangentSpace(), logreg())),
    "Tangent space": lambda sf: ("raw", make_pipeline(Covariances("oas"), TangentSpace(), logreg())),
    "Filter-bank tangent space": lambda sf: ("fb", None),
    "MDM": lambda sf: ("raw", make_pipeline(Covariances("oas"), MDM())),
}


def fold(name, X, y, block, b, sf):
    tr_m = block != b
    prep = folds.FoldPrep().fit(X[tr_m])
    Xs, keep = prep.transform(X)
    tr, te = tr_m & keep, (block == b) & keep
    if te.sum() == 0:  # every held-out trial rejected: nothing to score in this block (as AlignEEG)
        return te, np.array([], int)
    kind, clf = MODELS[name](sf)
    if kind == "bins":
        F = bins(Xs, sf)
    elif kind == "power":
        F = logpower(Xs, sf)
    elif kind == "raw":
        F = Xs.astype(np.float64)
    else:  # filter bank: tangent-space vectors per band, concatenated, then logistic regression
        parts = []
        for lo, hi in FB:
            Xb = bandpass(Xs, sf, lo, hi)
            ts = make_pipeline(Covariances("oas"), TangentSpace()).fit(Xb[tr])
            parts.append(ts.transform(Xb))
        F = np.concatenate(parts, axis=1)
        clf = make_pipeline(StandardScaler(), logreg())
    clf.fit(F[tr], y[tr])
    return te, clf.predict(F[te])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onset", type=float, required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    out = Path(f"results/bench/{a.tag}_classical.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    w0, w1 = (float(v) for v in a.full.split(","))
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["participant", "model"])
    rows = old.to_dict("records")
    done = set(zip(old.participant, old.model))
    for p in sorted(a.epochs.glob("sub-*.npz")):
        if all((p.stem, m) in done for m in MODELS):
            continue
        d = folds.load(p)
        y = (d["y"] - d["y"].min()).astype(np.int64)
        rel = d["times"] - a.onset
        X = d["X"][..., (rel >= w0 - 1e-9) & (rel < w1 - 1e-9)].astype(np.float32)
        sf = 1.0 / np.median(np.diff(d["times"]))
        pp = Path("results/bench/preds") / f"{a.tag}_classical_{p.stem}.npz"
        preds = dict(np.load(pp)) if pp.exists() else {}
        for name in MODELS:
            if (p.stem, name) in done:
                continue
            t = time.time()
            row = dict(participant=p.stem, model=name, family="classical")
            try:
                res = Parallel(n_jobs=a.jobs)(delayed(fold)(name, X, y, d["block"], b, sf)
                                              for b in np.unique(d["block"]))
                pred = np.full(len(y), -1)
                for te, pr in res:
                    pred[te] = pr
                ok = pred >= 0
                preds[name] = pred
                row.update(status="ok", balanced_acc=balanced_accuracy_score(y[ok], pred[ok]))
            except Exception as e:  # noqa: BLE001
                if any(m in f"{type(e).__name__}: {e}" for m in MEMORY):  # not recorded; a rerun retries it
                    print(a.tag, p.stem, name, "skipped, out of memory (retried on rerun)", flush=True)
                    continue
                row.update(status="not applicable", reason=f"{type(e).__name__}: {str(e)[:150]}")
            row["seconds"] = round(time.time() - t, 1)
            rows.append(row)
            print(a.tag, p.stem, name, row["status"], round(100 * row.get("balanced_acc", np.nan), 1),
                  row.get("reason", ""), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
        pp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pp, **preds)
    print("CLASSICAL_DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
