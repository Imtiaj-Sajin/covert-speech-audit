"""Development only (MEG blocks 1-8, leave-one-block-out): does adding an xDAWN covariance expert to the
v6 experts beat xDAWN + tangent space alone?  (xDAWN + tangent space: Barachant; to be cited.)

Fixed before the first run:
  experts   e = v5 evoked, q = log-normal band power, x = xDAWN + tangent space + logistic regression
  trials    folds.FoldPrep fitted on the training blocks, as code/benchmark_classical.py; all experts
            are trained and scored on the same kept trials
  pooling   log p(w) = sum_k a_k log p_k(w), a_k >= 0 fitted by maximum likelihood on the inner
            leave-one-block-out predictions of the training blocks (a small ridge keeps a_k finite)
  success   e+q+x beats x alone (paired over participants)

    python -W ignore code/v7_dev.py EPOCHS OUTDIR --window 6:8
"""
import argparse
import glob
import os
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

import benchmark_classical as bc
import folds
import forward_decoder as fd
import forward_v4 as v4
import forward_v6 as v6

COMBOS = ["e", "q", "x", "eq", "ex", "qx", "eqx"]


def norm(a):
    return a - logsumexp(a, axis=1, keepdims=True)


def experts(S, Cs, Xs, y, block, tr, te, sf):
    """log-probabilities of the three experts for the trials in te."""
    _, ev, _ = v4.fit_predict(S, y, block, tr, te, 16, return_ev=True)
    q = v6.lda_logp(v6.logpow_features(Cs, tr, y, 8), y, tr, te)
    _, clf = bc.MODELS["xDAWN + tangent space"](sf)
    x = clf.fit(Xs[tr], y[tr]).predict_log_proba(Xs[te])
    return {"e": norm(ev), "q": norm(q), "x": norm(x)}


def pool_weights(L, yi):
    """ML weights of the log-linear pool; L is (n_experts, n, C)."""
    def nll(a):
        z = np.tensordot(a, L, 1)
        z = norm(z)
        grad = np.einsum("knc,nc->k", L, np.exp(z)) - L[:, np.arange(len(yi)), yi].sum(1)
        return -z[np.arange(len(yi)), yi].sum() + 0.5 * (a @ a), grad + a
    return minimize(nll, np.full(len(L), 0.1), jac=True, bounds=[(0, None)] * len(L)).x


def run(path, t0, t1, outdir):
    X, y, block, times, S = v6.load(path, t0, t1, "separate")
    sf = 1.0 / np.median(np.diff(times))
    d = folds.load(Path(path))
    rel = d["times"] - t0
    Xw = d["X"][..., (rel >= -1e-9) & (rel < t1 - t0 - 1e-9)].astype(np.float32)
    Cs = [v6.band_covs(X, times, t0, t1, b, 4)[0] for b in v6.BANDS6]
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    dev = block <= 8
    pred = {c: np.full(len(y), -1) for c in COMBOS}
    for b in np.unique(block[dev]):
        tr0 = dev & (block != b)
        prep = folds.FoldPrep().fit(Xw[tr0])
        Xs, keep = prep.transform(Xw)
        Xs = Xs.astype(np.float64)
        tr, te = tr0 & keep, (block == b) & keep
        if te.sum() == 0:
            continue
        inner = {k: np.zeros((len(y), len(classes))) for k in "eqx"}
        for ib in np.unique(block[tr]):
            itr, ite = tr & (block != ib), tr & (block == ib)
            for k, v in experts(S, Cs, Xs, y, block, itr, ite, sf).items():
                inner[k][ite] = v
        test = experts(S, Cs, Xs, y, block, tr, te, sf)
        for c in COMBOS:
            a = pool_weights(np.stack([inner[k][tr] for k in c]), yi[tr])
            z = np.tensordot(a, np.stack([test[k] for k in c]), 1)
            pred[c][te] = classes[z.argmax(1)]
    ok = pred["x"] >= 0
    row = dict(participant=Path(path).stem, n=int(ok.sum()),
               **{c: balanced_accuracy_score(y[ok], pred[c][ok]) for c in COMBOS})
    np.savez(Path(outdir) / f"v7dev_pred_{Path(path).stem}.npz", y=y, **pred)
    print({k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("outdir")
    ap.add_argument("--window", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "sub-*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.outdir) for f in files))
    df.to_csv(Path(a.outdir) / "v7dev_meg_overt.csv", index=False)
    print((100 * df[COMBOS].mean()).round(1).to_string())
    from scipy.stats import wilcoxon
    diff = df.eqx - df.x
    print(f"eqx - x: {100 * diff.mean():+.1f} points, ahead {(diff > 0).sum()}/{len(df)}, "
          f"Wilcoxon p = {wilcoxon(diff).pvalue:.3g}")
    print("V7DEV_DONE")


if __name__ == "__main__":
    main()
