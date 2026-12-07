"""Information probe, round 4: every implemented field (code/info_probe.py, info_probe2.py, info_probe3.py)
in several settings, scored by the exact probe (code/gpu_probe.py, run on the CPU).

A variant = base transform + knob settings. Knobs are either global (bin width of the default 100 ms bins,
smoothing width, time-shift range, number of components K8, frame width) applied only while that variant's
features are computed, or class attributes of a parametrised copy of the transform defined below. The
original setting of every transform is included as variant "<name>" (no suffix); the reference is
reference_bins with its original setting. Settings are fixed here before any real-data result.

    python code/info_probe4.py --selftest --jobs 12
    python code/info_probe4.py EPOCHS OUTDIR --windows picture=0:2 silent=4:6 --jobs 12
"""
import argparse
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CI_PROBE_DEVICE", "cpu")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import hilbert
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, FastICA, SparseCoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

import gpu_probe as gp
import info_probe as ip
import info_probe2 as ip2
import info_probe3 as ip3
import math_battery as mb
import probe_windows as pw

flat = ip2.flat

# ---- global knobs ----------------------------------------------------------------------------------
KNOBS = dict(bin_w=0.1, smooth_w=0.05, frame_w=0.02)
DEFAULTS = dict(KNOBS, shift_s=mb.SHIFT_S, k8=ip3.K8)
_bins, _smooth, _frames = mb.bins, mb.smooth, ip3.frames


def bins(Z, sf, w=None):
    return _bins(Z, sf, KNOBS["bin_w"] if w is None else w)


def smooth(Z, sf, w=None):
    return _smooth(Z, sf, KNOBS["smooth_w"] if w is None else w)


def frames(Z, sf, w=None):
    return _bins(Z[:, :ip3.K8], sf, KNOBS["frame_w"] if w is None else w)


mb.bins, mb.smooth, ip3.frames = bins, smooth, frames


@contextmanager
def knobs(**kw):
    KNOBS.update({k: v for k, v in kw.items() if k in KNOBS})
    mb.SHIFT_S = kw.get("shift_s", DEFAULTS["shift_s"])
    ip3.K8 = kw.get("k8", DEFAULTS["k8"])
    try:
        yield
    finally:
        KNOBS.update({k: DEFAULTS[k] for k in KNOBS})
        mb.SHIFT_S, ip3.K8 = DEFAULTS["shift_s"], DEFAULTS["k8"]


# ---- parametrised copies (round 1) --------------------------------------------------------------------
class PointProcessP(ip.Wrap):
    THR = 1.5

    def fit(self, Z, y):
        self.m = mb.PointProcess(self.sf)
        self.m.thr = self.THR * mb.smooth(Z, self.sf).std((0, 2))
        return self


class FunctionalDataP(ip.T):
    KNOT = 0.05

    def fit(self, Z, y):
        from scipy.interpolate import BSpline
        L, deg = Z.shape[-1], 3
        nb = max(deg + 2, int(round(L / self.sf / self.KNOT)))
        x = np.linspace(0, 1, L)
        knots = np.r_[[0.0] * deg, np.linspace(0, 1, nb - deg + 1), [1.0] * deg]
        B = BSpline.design_matrix(np.clip(x, 0, 1 - 1e-9), knots, deg).toarray()
        self.P = B @ np.linalg.pinv(B.T @ B)
        return self

    def transform(self, Z):
        return (Z @ self.P).reshape(len(Z), -1)


class WienerP(ip.T):
    uses_labels = True
    FLOOR = 1e-3

    def fit(self, Z, y):
        F = np.fft.rfft(Z, axis=-1)
        cls = np.unique(y)
        mu = np.stack([F[y == c].mean(0) for c in cls])
        N = np.mean(np.concatenate([np.abs(F[y == c] - mu[i]) ** 2 for i, c in enumerate(cls)]), 0)
        nc = np.mean([(y == c).sum() for c in cls])
        S = np.clip((np.abs(mu - mu.mean(0)) ** 2).mean(0) - N / nc, 0, None)
        self.H = S / (S + N + 1e-30) + self.FLOOR
        return self

    def transform(self, Z):
        Zf = np.fft.irfft(np.fft.rfft(Z, axis=-1) * self.H[None], n=Z.shape[-1], axis=-1)
        return mb.bins(Zf, self.sf).reshape(len(Z), -1)


class SamplingP(ip.Sampling):
    fc = 12.0


class RiemannP(ip.T):
    EST, LAG = "oas", 0

    def _aug(self, Z):
        if not self.LAG:
            return Z
        return np.concatenate([Z[..., self.LAG:], Z[..., :-self.LAG]], 1)

    def fit(self, Z, y):
        self.cov = Covariances(self.EST)
        self.ts = TangentSpace().fit(self._cov(self._aug(Z)))
        return self

    def _cov(self, Z):
        C = self.cov.fit_transform(Z)
        return C + 1e-6 * np.trace(C, axis1=1, axis2=2)[:, None, None] / C.shape[1] * np.eye(C.shape[1])

    def transform(self, Z):
        return self.ts.transform(self._cov(self._aug(Z)))


class InfoGeometryP(ip.InfoGeometry):
    POST = "none"

    def transform(self, Z):
        D = super().transform(Z)
        return {"none": D, "log": np.log(D + 1e-12), "sqrt": np.sqrt(np.clip(D, 0, None))}[self.POST]


class TransportP(ip.Wrap):
    NLV = 9

    def fit(self, Z, y):
        self.m = type("Tx", (mb.Transport,), {"LV": np.linspace(0.1, 0.9, self.NLV)})(self.sf)
        return self


class GrassmannP(ip.Wrap):
    R = 3

    def fit(self, Z, y):
        self.m = type("Gx", (mb.Grassmann,), {"r": self.R})(self.sf)
        return self


class LieP(ip.T):
    FMAX = 20.0

    def transform(self, Z):
        L = Z.shape[-1]
        F = np.fft.rfft(Z * np.hanning(L), axis=-1)
        f = np.fft.rfftfreq(L, 1 / self.sf)
        F = F[..., (f > 0) & (f <= self.FMAX)]
        ref = F[:, :1] / (np.abs(F[:, :1]) + 1e-30)
        rel = F[:, 1:] * np.conj(ref) / (np.abs(F[:, 1:]) + 1e-30)
        return np.concatenate([np.log(np.abs(F) + 1e-30).reshape(len(Z), -1),
                               rel.real.reshape(len(Z), -1), rel.imag.reshape(len(Z), -1)], 1)


# ---- parametrised copies (round 2) --------------------------------------------------------------------
class TopologyP(ip2.Topology):
    BW = 0.02

    def transform(self, Z, block=None):
        D = mb.bins(Z, self.sf, self.BW)
        F = np.zeros((len(Z), Z.shape[1], 2, 5))
        for i in range(len(Z)):
            for k in range(Z.shape[1]):
                for s, f in enumerate((D[i, k], -D[i, k])):
                    p = ip2.persistence_1d(f)
                    top = np.r_[p[:3], np.zeros(max(0, 3 - len(p)))]
                    F[i, k, s] = [*top, p.sum(), (p > 0.5).sum()]
        return flat(F)


class SheafP(ip2.T2):
    BW = 0.05

    def fit(self, Z, y, block=None):
        D = mb.bins(Z, self.sf, self.BW)
        X0 = D[..., :-1].transpose(0, 2, 1).reshape(-1, D.shape[1])
        X1 = D[..., 1:].transpose(0, 2, 1).reshape(-1, D.shape[1])
        self.A = np.linalg.solve(X0.T @ X0 + 1e-3 * len(X0) * np.eye(X0.shape[1]), X0.T @ X1).T
        return self

    def transform(self, Z, block=None):
        D = mb.bins(Z, self.sf, self.BW)
        R = D[..., 1:] - np.einsum("jk,nkt->njt", self.A, D[..., :-1])
        return np.concatenate([np.log((R ** 2).sum(1) + 1e-12), flat(R)], 1)


class GenEigenP(ip2.GenEigen):
    NE = 2

    def fit(self, Z, y, block=None):
        from scipy.linalg import eigh
        C = ip2.trial_cov(Z)
        Ct = C.mean(0) + 1e-6 * np.eye(C.shape[1])
        self.W = np.concatenate([np.c_[V[:, :self.NE], V[:, -self.NE:]]
                                 for V in (eigh(C[y == c].mean(0), Ct)[1] for c in np.unique(y))], 1)
        return self


class RandomMatrixP(ip2.T2):
    EDGE = 1.0

    def _clean(self, Z):
        C = ip2.trial_cov(Z)
        w, V = np.linalg.eigh(C)
        k, T = C.shape[-1], Z.shape[-1]
        edge = self.EDGE * w.mean(-1, keepdims=True) * (1 + np.sqrt(k / T)) ** 2
        noise = w < edge
        fill = np.where(noise, w, 0).sum(-1, keepdims=True) / np.maximum(noise.sum(-1, keepdims=True), 1)
        w = np.maximum(np.where(noise, fill, w), 1e-10 * w.max(-1, keepdims=True))
        return np.einsum("nkr,nr,njr->nkj", V, w, V)

    def fit(self, Z, y, block=None):
        self.ts = TangentSpace().fit(self._clean(Z))
        return self

    def transform(self, Z, block=None):
        return self.ts.transform(self._clean(Z))


class TensorCPP(ip2.TensorCP):
    R = 10


class CompressedSensingP(ip2.T2):
    NNZ = 8

    def transform(self, Z, block=None):
        L = Z.shape[-1]
        t = np.arange(L) / self.sf
        atoms = []
        for f in (3, 5, 8, 12, 16, 20):
            if f >= self.sf / 2:
                continue
            for c in np.arange(0.05, t[-1], 0.1):
                g = np.exp(-((t - c) / 0.08) ** 2)
                atoms += [g * np.cos(2 * np.pi * f * (t - c)), g * np.sin(2 * np.pi * f * (t - c))]
        D = np.array(atoms)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        sc = SparseCoder(dictionary=D, transform_algorithm="omp", transform_n_nonzero_coefs=self.NNZ)
        return flat(sc.transform(Z.reshape(-1, L)).reshape(len(Z), -1))


class ConvexInvarianceP(ip2.ConvexInvariance):
    R = 5

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.mu = F.mean(0)
        M = np.stack([F[block == b].mean(0) - self.mu for b in np.unique(block)])
        self.U = np.linalg.svd(M, full_matrices=False)[2][:max(1, min(self.R, len(M) - 1))].T
        return self


class LowRankP(ip2.T2):
    MULT = 1.0

    def transform(self, Z, block=None):
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        beta = Z.shape[1] / Z.shape[2]
        omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
        s = np.where(s > self.MULT * omega * np.median(s, axis=1, keepdims=True), s, 0)
        return flat(mb.bins(np.einsum("nkr,nr,nrt->nkt", U, s, Vt), self.sf))


class BayesHierarchicalP(ip2.BayesHierarchical):
    DIMS = 40

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.pca = PCA(min(self.DIMS, F.shape[1], len(F) - 1)).fit(F)
        G = self.pca.transform(F)
        self.cls = np.unique(y)
        mu = np.stack([G[y == c].mean(0) for c in self.cls])
        nc = np.array([(y == c).sum() for c in self.cls])[:, None]
        s2 = np.mean(np.concatenate([(G[y == c] - mu[i]) ** 2 for i, c in enumerate(self.cls)]), 0)
        tau2 = np.clip(mu.var(0) - s2 / nc.mean(), 0, None)
        k = tau2 / (tau2 + s2 / nc)
        self.mu = G.mean(0) + k * (mu - G.mean(0))
        self.var = s2 + k * s2 / nc
        return self


class LatentEMP(ip2.LatentEM):
    S = 12


class HMMP(ip2.HMM):
    S = 5


# ---- parametrised copies (round 3) --------------------------------------------------------------------
class ExtremeValueP(ip2.T2):
    BLK = 0.25

    def transform(self, Z, block=None):
        n = max(1, int(round(self.BLK * self.sf)))
        m = Z.shape[-1] // n
        Zb = Z[..., :m * n].reshape(*Z.shape[:2], m, n)
        E = np.abs(hilbert(Z, axis=-1))[..., :m * n].reshape(*Z.shape[:2], m, n)
        return np.concatenate([flat(np.log(E.max(-1) + 1e-12)), flat(Zb.max(-1)), flat(Zb.min(-1))], 1)


class MutualInformationP(ip2.T2):
    uses_labels = True
    TOP = 40

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.idx = np.argsort(mutual_info_classif(F, y, random_state=0))[::-1][:self.TOP]
        return self

    def transform(self, Z, block=None):
        return flat(mb.bins(Z, self.sf))[:, self.idx]


class RateDistortionP(ip3.RateDistortion):
    NC = 32

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.sc = StandardScaler().fit(F)
        self.km = KMeans(min(self.NC, len(F) // 4), n_init=3, random_state=0).fit(self.sc.transform(F))
        return self


class ChannelCapacityP(ip3.ChannelCapacity):
    TOP = 60

    def fit(self, Z, y, block=None):
        F = np.fft.rfft(Z, axis=-1)
        cls = np.unique(y)
        mu = np.stack([F[y == c].mean(0) for c in cls])
        N = np.mean(np.concatenate([np.abs(F[y == c] - mu[i]) ** 2 for i, c in enumerate(cls)]), 0)
        nc = np.mean([(y == c).sum() for c in cls])
        S = np.clip((np.abs(mu - mu.mean(0)) ** 2).mean(0) - N / nc, 0, None)
        self.idx = np.argsort(np.log2(1 + S / (N + 1e-30)).ravel())[::-1][:self.TOP]
        return self


class SynergyP(ip2.T2):
    BW = 0.25

    def transform(self, Z, block=None):
        B = mb.bins(Z[:, :ip3.K8], self.sf, self.BW)
        i, j = np.triu_indices(B.shape[1], 1)
        return flat(B[:, i] * B[:, j])


class RecurrenceP(ip3.Recurrence):
    PCT = 20

    def fit(self, Z, y, block=None):
        X = ip3.frames(Z, self.sf).transpose(0, 2, 1)
        self.eps = np.percentile(np.linalg.norm(X[:, :, None] - X[:, None], axis=-1), self.PCT)
        return self


class SynchronisationP(ip3.Synchronisation):
    BANDS = ((4, 8), (8, 13), (13, 30))


class StochasticResonanceP(ip3.StochasticResonance):
    OFF = 1.0

    def transform(self, Z, block=None):
        F = flat(mb.bins(Z, self.sf))
        return norm.cdf((F - self.mu - self.OFF * self.sd) / self.sd)


class KalmanP(ip3.KalmanObservability):
    RQ = 0.5

    def fit(self, Z, y, block=None):
        super().fit(Z, y, block)
        self.R = self.RQ * self.Q
        return self


class ICAP(ip2.T2):
    NC = None

    def fit(self, Z, y, block=None):
        F = Z.transpose(0, 2, 1).reshape(-1, Z.shape[1])
        idx = np.random.default_rng(0).choice(len(F), min(len(F), 50000), replace=False)
        self.ica = FastICA(self.NC or Z.shape[1], random_state=0, max_iter=400,
                           whiten="unit-variance").fit(F[idx])
        return self

    def transform(self, Z, block=None):
        S = self.ica.transform(Z.transpose(0, 2, 1).reshape(-1, Z.shape[1])).reshape(len(Z), Z.shape[2], -1)
        S = S.transpose(0, 2, 1)
        return np.c_[flat(mb.bins(S, self.sf)), np.log(S.var(-1) + 1e-12)]


class BispectrumP(ip2.T2):
    FMAX = 12

    def transform(self, Z, block=None):
        X = Z[:, :ip3.K8]
        L = X.shape[-1]
        F = np.fft.rfft(X * np.hanning(L), axis=-1)
        f = np.fft.rfftfreq(L, 1 / self.sf)
        edges = np.arange(1, self.FMAX + 1)
        Bd = np.stack([F[..., (f >= a) & (f < a + 1)].mean(-1) for a in edges], -1)
        p1, p2 = np.array([(a, b) for a in range(len(edges)) for b in range(a, len(edges))
                           if a + b + 1 < len(edges)]).T
        B = Bd[..., p1] * Bd[..., p2] * np.conj(Bd[..., p1 + p2 + 1])
        return np.c_[flat(np.log(np.abs(B) + 1e-12)), flat(np.cos(np.angle(B))), flat(np.sin(np.angle(B)))]


# ---- variant table: name -> (class, class attributes, global knobs) ---------------------------------
def _v(base, cls, settings):
    out = {base: (cls, {}, {})}
    for suffix, attrs, kn in settings:
        out[f"{base}@{suffix}"] = (cls, attrs, kn)
    return out


B = lambda w: (f"bin{int(w * 1000)}", {}, {"bin_w": w})  # noqa: E731
VARIANTS = {}
for base, cls, settings in [
    ("reference_bins", ip.Bins, [B(0.05), B(0.2)]),
    ("point_process", PointProcessP, [(f"thr{t}", {"THR": t}, {}) for t in (1.0, 2.0, 2.5)]),
    ("time_warping", ip.TimeWarp, [("shift150", {}, {"shift_s": 0.15}), ("shift500", {}, {"shift_s": 0.5}), B(0.05)]),
    ("functional_data", FunctionalDataP, [(f"knot{int(k * 1000)}", {"KNOT": k}, {}) for k in (0.025, 0.1, 0.2)]),
    ("sampling_theory", SamplingP, [(f"fc{f}", {"fc": float(f)}, {}) for f in (3, 6, 20, 30)]),
    ("wiener_filter", WienerP, [B(0.05), B(0.2), ("floor100", {"FLOOR": 0.1}, {})]),
    ("matched_filter", ip.MatchedFilter, [("shift150", {}, {"shift_s": 0.15}), ("shift500", {}, {"shift_s": 0.5}),
                                          ("smooth20", {}, {"smooth_w": 0.02}), ("smooth100", {}, {"smooth_w": 0.1})]),
    ("riemannian", RiemannP, [("lwf", {"EST": "lwf"}, {}), ("scm", {"EST": "scm"}, {}),
                              ("lag2", {"LAG": 2}, {}), ("lag5", {"LAG": 5}, {})]),
    ("information_geometry", InfoGeometryP, [("log", {"POST": "log"}, {}), ("sqrt", {"POST": "sqrt"}, {})]),
    ("optimal_transport", TransportP, [("lv5", {"NLV": 5}, {}), ("lv19", {"NLV": 19}, {}),
                                       ("smooth100", {}, {"smooth_w": 0.1})]),
    ("grassmannian", GrassmannP, [(f"r{r}", {"R": r}, {}) for r in (1, 2, 5, 8)]),
    ("lie_group_invariants", LieP, [(f"fmax{f}", {"FMAX": float(f)}, {}) for f in (8, 12, 30)]),
    ("manifold_geometry", ip2.Manifold, [("smooth20", {}, {"smooth_w": 0.02}), ("smooth100", {}, {"smooth_w": 0.1})]),
    ("topology", TopologyP, [("bw10", {"BW": 0.01}, {}), ("bw50", {"BW": 0.05}, {})]),
    ("sheaf", SheafP, [("bw25", {"BW": 0.025}, {}), ("bw100", {"BW": 0.1}, {})]),
    ("generalised_eigen", GenEigenP, [(f"ne{n}", {"NE": n}, {}) for n in (1, 3, 5)]),
    ("random_matrix", RandomMatrixP, [("edge50", {"EDGE": 0.5}, {}), ("edge200", {"EDGE": 2.0}, {})]),
    ("tensor_cp", TensorCPP, [(f"r{r}", {"R": r}, {}) for r in (5, 20, 30)]),
    ("compressed_sensing", CompressedSensingP, [(f"nnz{n}", {"NNZ": n}, {}) for n in (4, 16, 32)]),
    ("convex_invariance", ConvexInvarianceP, [(f"r{r}", {"R": r}, {}) for r in (1, 3, 8)]),
    ("low_rank", LowRankP, [("mult50", {"MULT": 0.5}, {}), ("mult200", {"MULT": 2.0}, {})]),
    ("procrustes", ip2.Procrustes, [B(0.05), B(0.2)]),
    ("shrinkage", ip2.Shrinkage, [B(0.05), B(0.2)]),
    ("bayes_hierarchical", BayesHierarchicalP, [(f"d{d}", {"DIMS": d}, {}) for d in (10, 20, 80)]),
    ("latent_em", LatentEMP, [("s6", {"S": 6}, {}), ("s20", {"S": 20}, {})]),
    ("hmm", HMMP, [(f"s{s}", {"S": s}, {}) for s in (3, 8, 12)]),
    ("gaussian_process", ip2.GaussianProcess, [B(0.05), B(0.2)]),
    ("extreme_value", ExtremeValueP, [("blk100", {"BLK": 0.1}, {}), ("blk500", {"BLK": 0.5}, {})]),
    ("causal_adjustment", ip3.CausalAdjustment, [B(0.05), B(0.2)]),
    ("mutual_information", MutualInformationP, [(f"top{t}", {"TOP": t}, {}) for t in (20, 80, 160)]),
    ("rate_distortion", RateDistortionP, [(f"nc{n}", {"NC": n}, {}) for n in (8, 16, 64)]),
    ("channel_capacity", ChannelCapacityP, [(f"top{t}", {"TOP": t}, {}) for t in (20, 120, 240)]),
    ("synergy", SynergyP, [("k8", {}, {"k8": 8}), ("bw100", {"BW": 0.1}, {}), ("bw500", {"BW": 0.5}, {})]),
    ("transfer_entropy", ip3.TransferEntropy, [("k8", {}, {"k8": 8}), ("fw10", {}, {"frame_w": 0.01}),
                                               ("fw50", {}, {"frame_w": 0.05})]),
    ("recurrence", RecurrenceP, [("p10", {"PCT": 10}, {}), ("p30", {"PCT": 30}, {}), ("k8", {}, {"k8": 8})]),
    ("koopman_dmd", ip3.KoopmanDMD, [("k8", {}, {"k8": 8}), ("k10", {}, {"k8": 10}), ("fw50", {}, {"frame_w": 0.05})]),
    ("synchronisation", SynchronisationP, [("k8", {}, {"k8": 8}), ("k10", {}, {"k8": 10}),
                                           ("delta", {"BANDS": ((1, 4), (4, 8), (8, 13), (13, 30))}, {})]),
    ("stochastic_resonance", StochasticResonanceP, [(f"off{int(o * 10)}", {"OFF": o}, {}) for o in (0.0, 0.5, 2.0)]),
    ("kalman_observability", KalmanP, [("rq10", {"RQ": 0.1}, {}), ("rq200", {"RQ": 2.0}, {})]),
    ("ica", ICAP, [B(0.05), B(0.2), ("nc10", {"NC": 10}, {})]),
    ("bispectrum", BispectrumP, [("fmax8", {"FMAX": 8}, {}), ("fmax20", {"FMAX": 20}, {}), ("k8", {}, {"k8": 8})]),
]:
    VARIANTS.update(_v(base, cls, settings))
BASES = list(dict.fromkeys(n.split("@")[0] for n in VARIANTS))


def make(name):
    cls, attrs, kn = VARIANTS[name]
    return (type(name.replace("@", "_"), (cls,), attrs) if attrs else cls), kn


def feats(name, sf, Ztr, ytr, btr, Zte):
    cls, kn = make(name)
    with knobs(**kn):
        if issubclass(cls, ip2.T2):
            return ip2.features(cls, sf, Ztr, ytr, btr, Zte)
        return ip.features(cls, sf, Ztr, ytr, btr, Zte)


def probe(X, y, block, sf, names):
    import torch
    torch.set_num_threads(1)
    out = {n: [] for n in names}
    for b in np.unique(block):
        tr, te = block != b, block == b
        if not np.isin(y[te], y[tr]).all():
            continue
        prep = mb.Prep().fit(X[tr])
        Ztr, Zte = prep.transform(X[tr]), prep.transform(X[te])
        for n in names:
            try:
                bits = gp.info_bits(*feats(n, sf, Ztr, y[tr], block[tr], Zte), y[te], block[tr])
            except Exception as e:  # noqa: BLE001
                print("FAILED", n, repr(e)[:200], flush=True)
                bits = np.nan
            out[n].append((te.sum(), bits))
    res = {}
    for n, v in out.items():
        v = [(w, b) for w, b in v if np.isfinite(b)]
        res[n] = float(np.average([b for _, b in v], weights=[w for w, _ in v])) if v else np.nan
    return res


FROZEN = ["sampling_theory@fc30", "matched_filter@shift150", "recurrence@p30", "recurrence@k8",
          "sampling_theory", "procrustes@bin50"]  # round-4 MEG discovery, docs/infomax_plan.md


def task(path, window, t0, t1, base, outdir):
    import info_probe4 as me
    part = outdir / "parts" / f"{path.stem}__{window}__{base.replace('@', '_')}.csv"
    if part.exists():
        return
    names = [base] if "@" in base or base in me.FROZEN else [n for n in me.VARIANTS if n.split("@")[0] == base]
    if base != "reference_bins":
        names = ["reference_bins"] + names
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    r = me.probe(X, y, block, sf, names)
    rows = [dict(participant=path.stem, window=window, tf=k, bits=v) for k, v in r.items()
            if k != "reference_bins" or base == "reference_bins"]
    part.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(part, index=False)  # E: refuses renames, so no write-then-rename
    print(path.stem, window, base, {k: round(v, 4) for k, v in r.items()}, flush=True)


def synth_task(kind, seed, base):
    import info_probe4 as me
    names = [n for n in me.VARIANTS if n.split("@")[0] == base]
    return [dict(signal=kind, seed=seed, tf=k, bits=v) for k, v in me.probe(*ip.synth(kind, seed), names).items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path, nargs="?")
    ap.add_argument("outdir", type=Path, nargs="?")
    ap.add_argument("--windows", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--frozen", action="store_true", help="run only reference_bins and the frozen 6")
    a = ap.parse_args()
    print(len(VARIANTS), "variants of", len(BASES), "transforms", flush=True)
    if a.selftest:
        kinds = ["null", "locked", "jitter", "power"]
        rows = sum(Parallel(n_jobs=a.jobs)(delayed(synth_task)(k, 0, b) for b in BASES for k in kinds), [])
        df = pd.DataFrame(rows).pivot_table(index="tf", columns="signal", values="bits")[kinds]
        df = df.loc[list(VARIANTS)]
        out = Path("results/round4_selftest.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_rows", 500)
        print(df.round(3).to_string(), flush=True)
        return
    win = {w.split("=")[0]: tuple(float(v) for v in w.split("=")[1].split(":")) for w in a.windows}
    paths = sorted(a.epochs.glob("sub-*.npz"))
    keys = ["reference_bins"] + FROZEN if a.frozen else BASES
    jobs = [(p, w, *win[w], b, a.outdir) for b in keys for p in paths for w in win]
    Parallel(n_jobs=a.jobs, verbose=5)(delayed(task)(*j) for j in jobs)
    df = pd.concat([pd.read_csv(f) for f in sorted((a.outdir / "parts").glob("*.csv"))])
    df.to_csv(a.outdir / "round4.csv", index=False)
    s = pw.summarise(df)
    s.to_csv(a.outdir / "round4_summary.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    for w in win:
        print("\n==", w)
        print(s[s.window == w].sort_values("gain", ascending=False).drop(columns="window").round(4)
              .head(30).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
