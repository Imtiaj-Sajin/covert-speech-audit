"""Two further silent-naming candidates (screening, leave-one-block-out on the target participant).

  xdawn       XDAWN covariances + tangent space + logistic regression (within participant)
  pooled_fb   filter-bank tangent space trained on the target's training blocks PLUS all trials of
              the other six participants. Each participant's covariances are re-centred to the
              identity (Riemannian re-centring) using that participant's own training data only,
              so the participants share one tangent space.

Usage:
    python code/explore_pooled.py derivatives/epochs --out results/explore_pooled.csv
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.filter import filter_data
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folds

SFREQ = 200.0
BANDS = [(4, 8), (8, 13), (13, 30), (30, 40)]


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def band_windows(d):
    """Silent-window data per band, filtered on the full epoch."""
    return [folds.window(filter_data(d["X"].astype(np.float64), SFREQ, lo, hi, verbose=False),
                         d["times"], "silent") for lo, hi in BANDS]


def recentred_covs(Xbands, fit_mask, good):
    """Per-band OAS covariances re-centred with the Riemannian mean of the fit_mask trials."""
    out = []
    for Xb in Xbands:
        C = Covariances("oas").fit_transform(Xb[:, good])
        W = invsqrtm(mean_riemann(C[fit_mask]))
        out.append(W @ C @ W)
    return out


def common_good(prepared):
    """Channels that are good in every participant (needed to pool)."""
    return np.logical_and.reduce([p["good"] for p in prepared])


def prepare(path):
    d = folds.load(path)
    prep = folds.FoldPrep().fit(folds.window(d["X"], d["times"], "silent"))
    return dict(name=path.stem, y=d["y"], block=d["block"], bands=band_windows(d),
                good=prep.good, X=d["X"], times=d["times"])


def run_target(t, others, good):
    y, block = t["y"], t["block"]
    preds = {"xdawn": np.full(len(y), -1), "pooled_fb": np.full(len(y), -1)}
    Xs = folds.window(t["X"], t["times"], "silent")[:, good].astype(np.float64)
    # Source covariances: each other participant re-centred with all of its own trials
    src = [recentred_covs(o["bands"], np.ones(len(o["y"]), bool), good) for o in others]
    for b in np.unique(block):
        tr, te = block != b, block == b
        xd = XdawnCovariances(nfilter=2, estimator="oas")
        ts = TangentSpace()
        Ftr = ts.fit_transform(xd.fit_transform(Xs[tr], y[tr]))
        Fte = ts.transform(xd.transform(Xs[te]))
        preds["xdawn"][te] = logreg().fit(Ftr, y[tr]).predict(Fte)

        tgt = recentred_covs(t["bands"], tr, good)  # re-centre target with its training trials only
        feats_tr, feats_te = [], []
        for bi in range(len(BANDS)):
            ts = TangentSpace(metric="riemann").fit(np.eye(good.sum())[None])  # reference = identity
            pool = np.concatenate([s[bi] for s in src] + [tgt[bi][tr]])
            feats_tr.append(ts.transform(pool))
            feats_te.append(ts.transform(tgt[bi][te]))
        y_pool = np.concatenate([o["y"] for o in others] + [y[tr]])
        preds["pooled_fb"][te] = logreg().fit(np.hstack(feats_tr), y_pool).predict(np.hstack(feats_te))
    pdir = Path("results/preds")
    pdir.mkdir(parents=True, exist_ok=True)
    for k, p in preds.items():
        np.save(pdir / f"{k}_silent_{t['name']}.npy", p)
    return [dict(participant=t["name"], features=k, balanced_acc=balanced_accuracy_score(y, p))
            for k, p in preds.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/explore_pooled.csv"))
    args = parser.parse_args()
    data = Parallel(n_jobs=7)(delayed(prepare)(p) for p in sorted(args.epochs.glob("sub-*.npz")))
    good = common_good(data)
    print("common good channels:", int(good.sum()), flush=True)
    rows = Parallel(n_jobs=7)(delayed(run_target)(t, [o for o in data if o is not t], good)
                              for t in data)
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(args.out, index=False)
    table = df.pivot(index="participant", columns="features", values="balanced_acc")
    print(table.round(3).to_string())
    print("mean:", table.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
