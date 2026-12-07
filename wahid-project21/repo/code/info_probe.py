"""Information probe: how much object information does each mathematical transform expose?

Every field is reduced to a transform (feature map); no field gets its own decoder. All transforms are
scored by the same small probe (standardise, PCA to 40, shrinkage LDA, temperature fitted on training
blocks), as decodable information in bits on held-out blocks: log2(K) minus the probe's cross-entropy,
a lower bound on the information the transform exposes. Information gain of a transform = its bits minus
the bits of the reference (100 ms bins). Label-using transforms produce out-of-sample training features
by cross-fitting. Every fitted step (scaling, 20-component PCA, templates, filters, class means) uses
training blocks only.

    python code/info_probe.py --selftest                       # home-signal checks on synthetic data
    python code/info_probe.py derivatives/epochs --out results/info_probe.csv --jobs 8
    python code/info_probe.py F:/ci_data/karaone_deriv/karaone --dataset karaone --out results/info_probe_karaone.csv
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.distance import distance_kullback_sym
from pyriemann.utils.mean import mean_riemann
from scipy.stats import ttest_1samp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import math_battery as mb

WINDOW_SETS = {
    "meg": {"picture": (0.0, 2.0), "silent": (4.0, 6.0)},
    # KaraOne epochs are aligned on imagined-speech onset (code/prepare_karaone.py)
    "karaone": {"rest": (-7.0, -2.0), "prompt": (-2.0, 0.0), "imagined": (0.0, 5.0), "overt": (5.0, 7.0)},
}
WINDOWS = WINDOW_SETS["meg"]
MAX_DIM = 40


# ---- transforms: fit(Z, y) on training trials, transform(Z) -> (n, features) ----------------------
class T:
    uses_labels = False

    def __init__(self, sf):
        self.sf = sf

    def fit(self, Z, y):
        return self


class Bins(T):
    def transform(self, Z):
        return mb.bins(Z, self.sf).reshape(len(Z), -1)


class Wrap(T):
    """A FeatureMethod of math_battery used as a transform."""
    cls = None

    def fit(self, Z, y):
        self.m = self.cls(self.sf)
        self.m.features(Z, fit=True, y=y)
        return self

    def transform(self, Z):
        return self.m.features(Z)


class PointProcess(Wrap):
    cls = mb.PointProcess


class FunctionalData(Wrap):
    cls = mb.FunctionalData


class Wiener(Wrap):
    cls = mb.Wiener
    uses_labels = True


class Transport(Wrap):
    cls = mb.Transport


class Grassmann(Wrap):
    cls = mb.Grassmann


class LieInvariants(Wrap):
    cls = mb.ShiftInvariant


class Sampling(T):
    fc = 12.0

    def transform(self, Z):
        return mb.Sampling(self.sf).feats(Z, self.fc)


class TimeWarp(T):
    """Label-free alignment of each trial to the training template, then 100 ms bins."""

    def fit(self, Z, y):
        self.S, self.grid = mb.shift_grid(self.sf)
        self.T = mb.woody(mb.smooth(Z, self.sf), self.S, self.grid)
        return self

    def transform(self, Z):
        sh = mb.best_shift(mb.smooth(Z, self.sf), self.T, self.S, self.grid)
        return mb.bins(mb.cut(Z, sh, self.S), self.sf).reshape(len(Z), -1)


class MatchedFilter(T):
    """Maximum response over +-300 ms to each class template (class-wise aligned training means)."""
    uses_labels = True

    def fit(self, Z, y):
        m = mb.MatchedFilter(self.sf)
        m._fit(Z, y, None)
        self.m = m
        return self

    def transform(self, Z):
        Zs = mb.smooth(Z, self.sf)
        L, S = Zs.shape[-1], self.m.S
        sc = np.stack([np.einsum("nkt,ckt->nc", Zs[..., S + g:L - S + g], self.m.T) for g in self.m.grid])
        return sc.max(0)


class Riemann(T):
    def fit(self, Z, y):
        self.cov = Covariances("oas")
        self.ts = TangentSpace().fit(self.cov.fit_transform(Z))
        return self

    def transform(self, Z):
        return self.ts.transform(self.cov.transform(Z))


class InfoGeometry(T):
    """Jeffreys divergence of the trial covariance to each class's Fisher-Rao mean covariance."""
    uses_labels = True

    def fit(self, Z, y):
        self.cov = Covariances("oas")
        C = self.cov.fit_transform(Z)
        self.means = [mean_riemann(C[y == c]) for c in np.unique(y)]
        return self

    def transform(self, Z):
        C = self.cov.transform(Z)
        return np.array([[distance_kullback_sym(c, m) for m in self.means] for c in C])


TRANSFORMS = {"reference_bins": Bins, "point_process": PointProcess, "time_warping": TimeWarp,
              "functional_data": FunctionalData, "sampling_theory": Sampling, "wiener_filter": Wiener,
              "matched_filter": MatchedFilter, "riemannian": Riemann, "information_geometry": InfoGeometry,
              "optimal_transport": Transport, "grassmannian": Grassmann, "lie_group_invariants": LieInvariants}


# ---- probe ------------------------------------------------------------------------------------------
TEMPS = np.exp(np.linspace(np.log(0.2), np.log(5.0), 25))


def fit_probe(F, y):
    sc = StandardScaler().fit(F)
    A = sc.transform(F)
    p = PCA(min(MAX_DIM, A.shape[1], A.shape[0] - len(np.unique(y)) - 1)).fit(A)
    lda = mb.lda().fit(p.transform(A), y)
    return lambda G: lda.decision_function(p.transform(sc.transform(G)))


def log2_post(scores, T):
    z = scores / T
    z = z - z.max(1, keepdims=True)
    return (z - np.log(np.exp(z).sum(1, keepdims=True))) / np.log(2)


def info_bits(Ftr, ytr, Fte, yte, btr):
    """Decodable information in bits: log2(K) minus the held-out cross-entropy of a fixed probe
    (standardise, PCA to MAX_DIM, shrinkage LDA) whose temperature is fitted out-of-sample on the
    training blocks (two halves, each scored by a probe fitted on the other). A lower bound on
    I(object; features) for the held-out trials; about 0 without information, at most log2(K)."""
    cls = np.unique(ytr)
    k = np.searchsorted(cls, ytr)
    ub = np.unique(btr)
    half = np.isin(btr, ub[::2])
    S = np.empty((len(ytr), len(cls)))
    for h in (half, ~half):
        S[~h] = fit_probe(Ftr[h], ytr[h])(Ftr[~h])
    ce = [-np.mean(log2_post(S, T)[np.arange(len(k)), k]) for T in TEMPS]
    T = TEMPS[int(np.argmin(ce))]
    L = log2_post(fit_probe(Ftr, ytr)(Fte), T)
    return np.log2(len(cls)) + np.mean(L[np.arange(len(yte)), np.searchsorted(cls, yte)])


def features(cls, sf, Ztr, ytr, btr, Zte):
    """Training and test features. A transform fitted with labels gives out-of-sample training features by
    cross-fitting over two halves of the training blocks; its test features average the two halves, so
    training and test features have the same scale and neither was seen by the transform that made it."""
    if not cls.uses_labels:
        t = cls(sf).fit(Ztr, ytr)
        return t.transform(Ztr), ytr, t.transform(Zte)
    ub = np.unique(btr)
    half = np.isin(btr, ub[::2])
    Ftr, Fte = None, []
    for h in (half, ~half):
        t = cls(sf).fit(Ztr[h], ytr[h])
        F = t.transform(Ztr[~h])
        if Ftr is None:
            Ftr = np.empty((len(ytr), F.shape[1]))
        Ftr[~h] = F
        Fte.append(t.transform(Zte))
    return Ftr, ytr, np.mean(Fte, 0)


def probe(X, y, block, sf, names):
    """Decodable bits of each transform, leave-one-block-out, weighted by held-out trials."""
    out = {n: [] for n in names}
    for b in np.unique(block):
        tr, te = block != b, block == b
        if not np.isin(y[te], y[tr]).all():
            continue
        prep = mb.Prep().fit(X[tr])
        Ztr, Zte = prep.transform(X[tr]), prep.transform(X[te])
        for n in names:
            out[n].append((te.sum(), info_bits(*features(TRANSFORMS[n], sf, Ztr, y[tr], block[tr], Zte), y[te], block[tr])))
    return {n: float(np.average([b for _, b in v], weights=[w for w, _ in v])) for n, v in out.items()}


# ---- synthetic home-signal checks -------------------------------------------------------------------
def synth(kind, seed, n_obj=6, n_blk=8, per=5, C=20, sf=200.0, dur=2.0, amp=0.25):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / sf)
    y = np.tile(np.repeat(np.arange(n_obj), per), n_blk)
    block = np.repeat(np.arange(n_blk), n_obj * per)
    mix = rng.standard_normal((C, C)) / np.sqrt(C)
    noise = rng.standard_normal((len(y), C, t.size))
    noise = mb.smooth(noise, sf, 0.02)
    X = np.einsum("cd,ndt->nct", mix, noise)
    X /= X.std()
    pat = rng.standard_normal((n_obj, C))
    for i in range(len(y)):
        if kind == "locked":
            w = np.exp(-((t - 1.0) / 0.1) ** 2) * np.sin(2 * np.pi * 6 * (t - 1.0))
        elif kind == "jitter":
            t0 = 1.0 + rng.uniform(-0.3, 0.3)
            w = np.exp(-((t - t0) / 0.1) ** 2) * np.sin(2 * np.pi * 6 * (t - t0))
        elif kind == "power":
            w = 0.7 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
        else:
            w = 0 * t
        X[i] += amp * np.outer(pat[y[i]], w)
    return X, y, block, sf


def selftest(jobs):
    kinds = ["null", "locked", "jitter", "power"]
    res = Parallel(n_jobs=jobs)(delayed(lambda k, s: dict(signal=k, seed=s, **probe(*synth(k, s), list(TRANSFORMS))))(k, s)
                                for k in kinds for s in range(3))
    df = pd.DataFrame(res).groupby("signal", sort=False).mean().drop(columns="seed").T
    pd.set_option("display.width", 200)
    print("decodable information, bits (mean of 3 synthetic participants); max log2(6) = 2.585\n")
    print(df[kinds].round(3).to_string())
    return df


def run(path, window, windows):
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    t0, t1 = windows[window]
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    r = probe(X, y, block, sf, list(TRANSFORMS))
    print(Path(path).stem, window, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return [dict(participant=Path(path).stem, window=window, transform=k, bits=v) for k, v in r.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path, nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dataset", choices=list(WINDOW_SETS), default="meg")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.jobs)
        return
    win = WINDOW_SETS[a.dataset]
    rows = sum(Parallel(n_jobs=a.jobs)(delayed(run)(p, w, win) for p in sorted(a.epochs.glob("sub-*.npz"))
                                       for w in win), [])
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    ref = df[df["transform"] == "reference_bins"].set_index(["participant", "window"]).bits
    df["gain"] = df.bits - df.set_index(["participant", "window"]).index.map(ref).values
    s = []
    for (w, t), g in df.groupby(["window", "transform"], sort=False):
        s.append(dict(window=w, transform=t, bits=g.bits.mean(),
                      p_info=ttest_1samp(g.bits, 0, alternative="greater").pvalue,
                      gain=g.gain.mean(),
                      p_gain=ttest_1samp(g.gain, 0, alternative="greater").pvalue if t != "reference_bins" else np.nan))
    s = pd.DataFrame(s)
    s["holm_p_info"] = np.nan
    for w in s.window.unique():
        m = (s.window == w) & (s["transform"] != "reference_bins")
        s.loc[m, "holm_p_info"] = mb.holm(s.loc[m, "p_info"])
    s.to_csv(a.out.with_name(a.out.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
