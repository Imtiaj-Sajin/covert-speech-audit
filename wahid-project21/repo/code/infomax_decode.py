"""Information-maximising decoding of each trial window, with nested selection and an information estimate.

For every participant and window (baseline, picture, action, silent, overt), the object is decoded by
leave-one-block-out. Within each outer fold the candidate feature/decoder pipelines are compared by an inner
leave-one-block-out over the training blocks only, and the best is refitted on all training blocks and applied
once to the held-out block; nothing is chosen on the held-out block. Candidates (all scaling, PCA and
covariance steps fitted on training trials):
    bins    - window mean in 0.25 s bins per channel, z-scored, PCA (<= 60), shrinkage LDA
    mean    - log mean envelope per channel, z-scored, shrinkage LDA
    tangent - PCA (20) of the channels, OAS covariance, Riemannian tangent space, logistic regression
Outputs per participant and window: balanced accuracy, permutation p (labels permuted within blocks against
the fixed predictions, 1000 times), and the information extracted, I(true; predicted) in bits per trial,
bias-corrected by subtracting the mean of the same permutation null. Because the predictions are a function
of the signal, this is a lower bound on the information the signal carries about the object (data-processing
inequality).

    python code/infomax_decode.py derivatives/epochs_hg --out results/infomax_hg.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

WINDOWS = {"baseline": (-0.5, 0.0), "picture": (0.0, 2.0), "action": (2.0, 4.0), "silent": (4.0, 6.0),
           "overt": (6.0, 8.0)}
N_PERM = 1000


def feat_bins(X, sf, bin_s=0.25):
    n = max(1, int(round(bin_s * sf)))
    k = X.shape[-1] // n
    return X[..., :k * n].reshape(*X.shape[:-1], k, n).mean(-1).reshape(len(X), -1)


def candidates(sf, n_train):
    lda = lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")  # noqa: E731
    return {
        "bins": make_pipeline(FunctionTransformer(lambda X: feat_bins(X, sf)), StandardScaler(),
                              PCA(n_components=0.95, svd_solver="full"), lda()),
        "mean": make_pipeline(FunctionTransformer(lambda X: np.log(np.abs(X).mean(-1) + 1e-30)), StandardScaler(),
                              lda()),
        "tangent": make_pipeline(ChannelPCA(20), Covariances("oas"), TangentSpace(),
                                 StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    }


class ChannelPCA:
    """PCA across channels (fitted on training trials), applied to every time sample."""

    def __init__(self, n):
        self.n = n

    def fit(self, X, y=None):
        Z = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
        self.mu = Z.mean(0)
        self.sd = Z.std(0) + 1e-30
        self.pca = PCA(n_components=min(self.n, X.shape[1])).fit((Z - self.mu) / self.sd)
        return self

    def transform(self, X):
        Z = (X.transpose(0, 2, 1) - self.mu) / self.sd
        return np.einsum("ntc,kc->nkt", Z, self.pca.components_)

    def get_params(self, deep=True):
        return {"n": self.n}

    def set_params(self, **p):
        self.n = p.get("n", self.n)
        return self


def fit_score(pipe, Xtr, ytr, Xte, yte):
    from sklearn.base import clone
    m = clone(pipe)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def nested_lobo(X, y, block, sf):
    pred = np.full(len(y), -1)
    chosen = []
    ub = np.unique(block)
    for b in ub:
        tr, te = block != b, block == b
        cands = candidates(sf, tr.sum() - tr.sum() // len(ub))
        inner = {}
        for name, pipe in cands.items():
            yy, pp = [], []
            for bi in np.unique(block[tr]):
                itr, ite = tr & (block != bi), tr & (block == bi)
                try:
                    pp.append(fit_score(pipe, X[itr], y[itr], X[ite], y[ite]))
                    yy.append(y[ite])
                except Exception:  # noqa: BLE001
                    pp, yy = [], []
                    break
            inner[name] = balanced_accuracy_score(np.concatenate(yy), np.concatenate(pp)) if pp else -1
        best = max(inner, key=inner.get)
        chosen.append(best)
        pred[te] = fit_score(cands[best], X[tr], y[tr], X[te], y[te])
    return pred, chosen


def mutual_info_bits(y, p):
    labs = np.unique(np.r_[y, p])
    idx = {v: i for i, v in enumerate(labs)}
    C = np.zeros((len(labs), len(labs)))
    for a, b in zip(y, p):
        C[idx[a], idx[b]] += 1
    P = C / C.sum()
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / (px @ py)[nz])).sum())


def perm_stats(y, pred, block, rng):
    acc = balanced_accuracy_score(y, pred)
    mi = mutual_info_bits(y, pred)
    null_acc, null_mi = np.empty(N_PERM), np.empty(N_PERM)
    for i in range(N_PERM):
        yp = y.copy()
        for b in np.unique(block):
            m = block == b
            yp[m] = rng.permutation(y[m])
        null_acc[i] = balanced_accuracy_score(yp, pred)
        null_mi[i] = mutual_info_bits(yp, pred)
    p = (1 + (null_acc >= acc).sum()) / (N_PERM + 1)
    return acc, p, mi - null_mi.mean(), (1 + (null_mi >= mi).sum()) / (N_PERM + 1)


def run(path, window):
    d = np.load(path)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    sf = 1.0 / np.median(np.diff(times))
    t0, t1 = WINDOWS[window]
    Xw = X[..., (times >= t0) & (times < t1)].astype(np.float64)
    ok = np.isfinite(Xw).all(axis=(1, 2))
    Xw, y, block = Xw[ok], y[ok], block[ok]
    pred, chosen = nested_lobo(Xw, y, block, sf)
    keep = pred >= 0
    acc, p, mi, p_mi = perm_stats(y[keep], pred[keep], block[keep], np.random.default_rng(0))
    out = dict(participant=path.stem, window=window, balanced_acc=acc, chance=1 / len(np.unique(y)), p=p,
               info_bits=mi, p_info=p_mi, n_trials=int(keep.sum()),
               chosen=";".join(f"{c}:{chosen.count(c)}" for c in sorted(set(chosen))))
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(p, w) for p in sorted(a.epochs.glob("sub-*.npz")) for w in WINDOWS]
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(p, w) for p, w in jobs)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    for w, g in df.groupby("window", sort=False):
        t = ttest_1samp(g.balanced_acc, g.chance.iloc[0], alternative="greater")
        print(f"{w:9s} acc {100 * g.balanced_acc.mean():5.1f}% (chance {100 * g.chance.iloc[0]:.1f}) "
              f"t-test p={t.pvalue:.4f}  sig participants {int((g.p < 0.05).sum())}/{len(g)}  "
              f"info {g.info_bits.mean():.4f} bits/trial", flush=True)


if __name__ == "__main__":
    main()
