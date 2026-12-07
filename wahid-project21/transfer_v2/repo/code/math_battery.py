"""Decoders from eleven mathematical fields, applied to the MEG silent-naming window.

Each decoder is one field's answer to the problem of a weak object code whose onset varies from trial to
trial. The picture window (0-2 s) is the positive control; the silent window (4-6 s) is the test.
Leave-one-block-out per participant; every fitted step (channel scaling, 20-component PCA, templates,
filters, classifiers) uses training blocks only. Plan fixed in docs/infomax_plan.md (addendum).

    reference_bins        100 ms bin means, shrinkage LDA (the paper's decoder; not counted)
    point_process         signed threshold crossings of each component: event counts per 100 ms, first latency
    time_warping          latent onset: class-wise alignment (+-300 ms); test trial scored at its best alignment
    functional_data       cubic B-spline coefficients of each component, knots every 50 ms
    sampling_theory       Nyquist-minimal Fourier representation; cut-off chosen by inner leave-one-block-out
    wiener_filter         Wiener gain from the bias-corrected object-signal spectrum and the residual spectrum
    matched_filter        class templates (class-wise alignment), maximum response over +-300 ms
    riemannian            OAS covariance, tangent space, logistic regression
    information_geometry  minimum Jeffreys divergence to the Fisher-Rao (affine-invariant) class mean
    optimal_transport     1-D Wasserstein quantile embedding of each component's envelope over time
    grassmannian          projector embedding of the trial's 3-dimensional component subspace
    lie_group_invariants  time-shift-invariant Fourier magnitudes and phases relative to the first component

    python code/math_battery.py derivatives/epochs --out results/math_battery.csv --jobs 8
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.interpolate import BSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert
from scipy.stats import ttest_1samp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOWS = {"picture": (0.0, 2.0), "silent": (4.0, 6.0)}
K = 20
SHIFT_S, STEP_S = 0.3, 0.025
N_PERM = 1000


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def head(pca=True):
    steps = [StandardScaler()] + ([PCA(0.95, svd_solver="full")] if pca else []) + [lda()]
    return make_pipeline(*steps)


def bins(Z, sf, w=0.1):
    n = max(1, int(round(w * sf)))
    m = Z.shape[-1] // n
    return Z[..., :m * n].reshape(*Z.shape[:-1], m, n).mean(-1)


def smooth(Z, sf, w=0.05):
    return uniform_filter1d(Z, max(1, int(round(w * sf))), axis=-1)


def shift_grid(sf):
    S = int(round(SHIFT_S * sf))
    return S, np.arange(-S, S + 1, max(1, int(round(STEP_S * sf))))


def cut(Z, sh, S):
    L = Z.shape[-1]
    return np.stack([Z[i, :, S + s:L - S + s] for i, s in enumerate(sh)])


def best_shift(Z, T, S, grid):
    L = Z.shape[-1]
    Tn = T / (np.linalg.norm(T) + 1e-30)
    sc = []
    for g in grid:
        seg = Z[..., S + g:L - S + g]
        sc.append(np.einsum("nkt,kt->n", seg, Tn) / (np.linalg.norm(seg, axis=(1, 2)) + 1e-30))
    return grid[np.argmax(np.stack(sc, 1), 1)]


def woody(Z, S, grid, it=4):
    sh = np.zeros(len(Z), int)
    for _ in range(it):
        sh = best_shift(Z, cut(Z, sh, S).mean(0), S, grid)
    return cut(Z, sh, S).mean(0)


class Prep:
    """Robust channel scaling and PCA to K components, fitted on training trials."""

    def fit(self, X):
        Z = X.transpose(0, 2, 1).reshape(-1, X.shape[1])
        self.med = np.median(Z, 0)
        q25, q75 = np.percentile(Z, [25, 75], 0)
        self.iqr = q75 - q25 + 1e-30
        Zs = (Z - self.med) / self.iqr
        idx = np.random.default_rng(0).choice(len(Zs), min(len(Zs), 100_000), replace=False)
        self.pca = PCA(min(K, X.shape[1])).fit(Zs[idx])
        self.sd = np.sqrt(self.pca.explained_variance_) + 1e-30
        return self

    def transform(self, X):
        Z = (X.transpose(0, 2, 1) - self.med) / self.iqr - self.pca.mean_
        return np.einsum("ntc,kc->nkt", Z, self.pca.components_) / self.sd[None, :, None]


class Method:
    def __init__(self, sf):
        self.sf = sf

    def fit(self, X, y, block):
        self.prep = Prep().fit(X)
        self._fit(self.prep.transform(X), y, block)
        return self

    def predict(self, X):
        return self._predict(self.prep.transform(X))


class FeatureMethod(Method):
    pca = True

    def _fit(self, Z, y, block):
        self.clf = head(self.pca).fit(self.features(Z, fit=True, y=y), y)

    def _predict(self, Z):
        return self.clf.predict(self.features(Z))


class Reference(FeatureMethod):
    pca = False

    def features(self, Z, fit=False, y=None):
        return bins(Z, self.sf).reshape(len(Z), -1)


class PointProcess(FeatureMethod):
    """Signed events: upward crossings of +thr and downward crossings of -thr of each (smoothed) component,
    counted in 100 ms bins and summarised by first-event latency."""

    def features(self, Z, fit=False, y=None):
        Zs = smooth(Z, self.sf)
        if fit:
            self.thr = 1.5 * Zs.std((0, 2))
        th = self.thr[None, :, None]
        up = (Zs[..., 1:] > th) & (Zs[..., :-1] <= th)
        dn = (Zs[..., 1:] < -th) & (Zs[..., :-1] >= -th)
        feats = []
        for ev in (up, dn):
            feats.append(bins(ev.astype(float), self.sf).reshape(len(Z), -1))
            feats.append(np.where(ev.any(-1), ev.argmax(-1), ev.shape[-1]) / self.sf)
        return np.concatenate(feats, 1)


class TimeWarp(Method):
    """Latent onset: training trials aligned to their class template (class-wise Woody); a test trial is
    aligned to each class template in turn and scored by the LDA log-posterior of that class."""

    def _fit(self, Z, y, block):
        Zs = smooth(Z, self.sf)
        self.S, self.grid = shift_grid(self.sf)
        self.classes = np.unique(y)
        self.T, F, yy = [], [], []
        for c in self.classes:
            T = woody(Zs[y == c], self.S, self.grid)
            self.T.append(T)
            sh = best_shift(Zs[y == c], T, self.S, self.grid)
            F.append(bins(cut(Z[y == c], sh, self.S), self.sf).reshape((y == c).sum(), -1))
            yy.append(y[y == c])
        self.clf = head().fit(np.concatenate(F), np.concatenate(yy))

    def _predict(self, Z):
        Zs = smooth(Z, self.sf)
        lp = np.empty((len(Z), len(self.classes)))
        for i, T in enumerate(self.T):
            F = bins(cut(Z, best_shift(Zs, T, self.S, self.grid), self.S), self.sf).reshape(len(Z), -1)
            lp[:, i] = self.clf.predict_log_proba(F)[:, i]
        return self.classes[lp.argmax(1)]


class FunctionalData(FeatureMethod):
    def features(self, Z, fit=False, y=None):
        if fit:
            L, deg = Z.shape[-1], 3
            nb = max(8, int(round(L / self.sf / 0.05)))  # knots every 50 ms
            x = np.linspace(0, 1, L)
            knots = np.r_[[0.0] * deg, np.linspace(0, 1, nb - deg + 1), [1.0] * deg]
            B = BSpline.design_matrix(np.clip(x, 0, 1 - 1e-9), knots, deg).toarray()
            self.P = B @ np.linalg.inv(B.T @ B)
        return (Z @ self.P).reshape(len(Z), -1)


class Sampling(Method):
    FC = (3.0, 6.0, 12.0, 20.0)

    def feats(self, Z, fc):
        F = np.fft.rfft(Z, axis=-1)
        F = F[..., np.fft.rfftfreq(Z.shape[-1], 1 / self.sf) <= fc]
        return np.concatenate([F.real, F.imag], -1).reshape(len(Z), -1)

    def _fit(self, Z, y, block):
        score = {}
        for fc in self.FC:
            F = self.feats(Z, fc)
            yy, pp = [], []
            for b in np.unique(block):
                tr, te = block != b, block == b
                pp.append(head().fit(F[tr], y[tr]).predict(F[te]))
                yy.append(y[te])
            score[fc] = balanced_accuracy_score(np.concatenate(yy), np.concatenate(pp))
        self.fc = max(score, key=score.get)
        self.clf = head().fit(self.feats(Z, self.fc), y)

    def _predict(self, Z):
        return self.clf.predict(self.feats(Z, self.fc))


class Wiener(FeatureMethod):
    def features(self, Z, fit=False, y=None):
        F = np.fft.rfft(Z, axis=-1)
        if fit:
            cls = np.unique(y)
            mu = np.stack([F[y == c].mean(0) for c in cls])
            N = np.mean(np.concatenate([np.abs(F[y == c] - mu[i]) ** 2 for i, c in enumerate(cls)]), 0)
            nc = np.mean([(y == c).sum() for c in cls])
            S = np.clip((np.abs(mu - mu.mean(0)) ** 2).mean(0) - N / nc, 0, None)
            self.H = S / (S + N + 1e-30) + 1e-3
        Zf = np.fft.irfft(F * self.H[None], n=Z.shape[-1], axis=-1)
        return bins(Zf, self.sf).reshape(len(Z), -1)


class MatchedFilter(Method):
    def _fit(self, Z, y, block):
        Zs = smooth(Z, self.sf)
        self.S, self.grid = shift_grid(self.sf)
        self.classes = np.unique(y)
        T = np.stack([woody(Zs[y == c], self.S, self.grid) for c in self.classes])
        T = T - T.mean(0)
        self.T = T / (np.linalg.norm(T, axis=(1, 2), keepdims=True) + 1e-30)

    def _predict(self, Z):
        Zs = smooth(Z, self.sf)
        L, S = Zs.shape[-1], self.S
        sc = np.stack([np.einsum("nkt,ckt->nc", Zs[..., S + g:L - S + g], self.T) for g in self.grid])
        return self.classes[sc.max(0).argmax(1)]


class Riemann(Method):
    def _fit(self, Z, y, block):
        self.m = make_pipeline(Covariances("oas"), TangentSpace(), StandardScaler(),
                               LogisticRegression(max_iter=2000)).fit(Z, y)

    def _predict(self, Z):
        return self.m.predict(Z)


class InfoGeometry(Method):
    def _fit(self, Z, y, block):
        self.m = make_pipeline(Covariances("oas"),
                               MDM(metric=dict(mean="riemann", distance="kullback_sym"))).fit(Z, y)

    def _predict(self, Z):
        return self.m.predict(Z)


class Transport(FeatureMethod):
    LV = np.linspace(0.1, 0.9, 9)

    def features(self, Z, fit=False, y=None):
        env = smooth(np.abs(hilbert(Z, axis=-1)), self.sf)
        mass = env.sum(-1, keepdims=True)
        cdf = np.cumsum(env, -1) / mass
        q = np.stack([(cdf < lv).sum(-1) for lv in self.LV], -1) / self.sf
        return np.concatenate([q.reshape(len(Z), -1), np.log(mass[..., 0])], 1)


class Grassmann(FeatureMethod):
    r = 3

    def features(self, Z, fit=False, y=None):
        U = np.linalg.svd(Z, full_matrices=False)[0][..., :self.r]
        P = U @ U.transpose(0, 2, 1)
        iu = np.triu_indices(Z.shape[1])
        return P[:, iu[0], iu[1]]


class ShiftInvariant(FeatureMethod):
    def features(self, Z, fit=False, y=None):
        L = Z.shape[-1]
        F = np.fft.rfft(Z * np.hanning(L), axis=-1)
        f = np.fft.rfftfreq(L, 1 / self.sf)
        F = F[..., (f > 0) & (f <= 20)]
        ref = F[:, :1] / (np.abs(F[:, :1]) + 1e-30)
        rel = F[:, 1:] * np.conj(ref) / (np.abs(F[:, 1:]) + 1e-30)
        return np.concatenate([np.log(np.abs(F) + 1e-30).reshape(len(Z), -1),
                               rel.real.reshape(len(Z), -1), rel.imag.reshape(len(Z), -1)], 1)


METHODS = {"reference_bins": Reference, "point_process": PointProcess, "time_warping": TimeWarp,
           "functional_data": FunctionalData, "sampling_theory": Sampling, "wiener_filter": Wiener,
           "matched_filter": MatchedFilter, "riemannian": Riemann, "information_geometry": InfoGeometry,
           "optimal_transport": Transport, "grassmannian": Grassmann, "lie_group_invariants": ShiftInvariant}


def perm_p(y, pred, block, rng, n_perm):
    acc = balanced_accuracy_score(y, pred)
    null = np.empty(n_perm)
    for i in range(n_perm):
        yp = y.copy()
        for b in np.unique(block):
            m = block == b
            yp[m] = rng.permutation(y[m])
        null[i] = balanced_accuracy_score(yp, pred)
    return acc, (1 + (null >= acc).sum()) / (n_perm + 1)


def run(path, window, method, n_perm):
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    t0, t1 = WINDOWS[window]
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    pred = np.full(len(y), -1)
    err = ""
    try:
        for b in np.unique(block):
            tr, te = block != b, block == b
            pred[te] = METHODS[method](sf).fit(X[tr], y[tr], block[tr]).predict(X[te])
        acc, p = perm_p(y, pred, block, np.random.default_rng(0), n_perm)
    except Exception as e:  # noqa: BLE001
        acc, p, err = np.nan, np.nan, repr(e)[:200]
    out = dict(participant=Path(path).stem, window=window, method=method, balanced_acc=acc,
               chance=1 / len(np.unique(y)), p=p, n_trials=len(y), error=err)
    print(out, flush=True)
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0.0
    for i, j in enumerate(order):
        run_max = max(run_max, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run_max
    return adj


def summarise(df):
    rows = []
    for (w, m), g in df.groupby(["window", "method"], sort=False):
        g = g.dropna(subset=["balanced_acc"])
        t = ttest_1samp(g.balanced_acc, g.chance.iloc[0], alternative="greater") if len(g) > 1 else None
        rows.append(dict(window=w, method=m, mean_acc=g.balanced_acc.mean(), chance=g.chance.iloc[0],
                         group_p=t.pvalue if t else np.nan, sig_participants=int((g.p < 0.05).sum()),
                         n=len(g)))
    s = pd.DataFrame(rows)
    s["holm_p"] = np.nan
    for w in s.window.unique():
        m = (s.window == w) & (s.method != "reference_bins")
        s.loc[m, "holm_p"] = holm(s.loc[m, "group_p"].fillna(1.0))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    jobs = [(p, w, m) for p in sorted(a.epochs.glob("sub-*.npz")) for w in WINDOWS
            for m in a.methods.split(",")]
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(p, w, m, a.perm) for p, w, m in jobs)
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    s = summarise(df)
    s.to_csv(a.out.with_name(a.out.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
