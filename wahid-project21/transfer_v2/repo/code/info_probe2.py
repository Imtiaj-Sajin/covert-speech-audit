"""Information probe, round 2: fields 16-30, each reduced to one transform and scored by the same probe as
code/info_probe.py (bits on held-out blocks; gain over the 100 ms bin reference).

    16 manifold_geometry     trajectory speed, curvature, tortuosity and displacement in component space
    17 topology              0-dim sublevel/superlevel persistence of each component's time course
    18 sheaf                 time-graph sheaf with a learned restriction map x(t+1) ~ A x(t): edge discord
    19 generalised_eigen     one-vs-rest CSP (generalised eigenvectors of class vs total covariance), log-variance
    20 random_matrix         Marchenko-Pastur cleaned trial covariance, tangent space
    21 tensor_cp             CP/PARAFAC (trials x components x time, rank 10) trial loadings
    22 compressed_sensing    sparse codes (OMP, 8 atoms) over a Gabor dictionary
    23 convex_invariance     bins with the between-block (drift) subspace projected out
    24 low_rank              Gavish-Donoho optimal singular-value threshold of each trial, then bins
    25 procrustes            per-block re-centring (whitening by the block mean covariance), then bins
    26 shrinkage             positive-part James-Stein shrinkage of each trial towards the training mean
    27 bayes_hierarchical    log-likelihood under empirical-Bayes shrunken class means
    28 latent_em             EM latent-onset model per class (+-300 ms): marginal log-likelihood
    29 hmm                   Gaussian hidden Markov model (5 states): state occupancy and transitions
    30 gaussian_process      GP posterior-mean smoothing (hyperparameters by marginal likelihood), then bins

Fitted steps use training blocks only; label-using transforms are cross-fitted (as in info_probe). Block
labels (not object labels) are used by convex_invariance and procrustes; a held-out block is treated as
one block.

    python code/info_probe2.py --selftest --jobs 8
    python code/info_probe2.py EPOCHS OUT.csv --windows picture=0:2 silent=4:6 --jobs 8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.tangentspace import TangentSpace
from scipy.linalg import eigh
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, SparseCoder

import info_probe as ip
import math_battery as mb
import probe_windows as pw


class T2:
    uses_labels = False

    def __init__(self, sf):
        self.sf = sf

    def fit(self, Z, y, block=None):
        return self


def flat(A):
    return A.reshape(len(A), -1)


class Reference(T2):
    def transform(self, Z, block=None):
        return flat(mb.bins(Z, self.sf))


# 16 ---------------------------------------------------------------------------------------------------
class Manifold(T2):
    def transform(self, Z, block=None):
        Zs = mb.smooth(Z, self.sf)
        v = np.diff(Zs, axis=-1) * self.sf
        a = np.diff(v, axis=-1) * self.sf
        sp = np.linalg.norm(v, axis=1)
        num = sp[:, 1:] ** 2 * np.linalg.norm(a, axis=1) ** 2 - np.einsum("nkt,nkt->nt", v[..., 1:], a) ** 2
        curv = np.sqrt(np.clip(num, 0, None)) / (sp[:, 1:] ** 3 + 1e-12)
        disp = Zs[..., -1] - Zs[..., 0]
        tort = np.log(sp.sum(1) / self.sf / (np.linalg.norm(disp, axis=1) + 1e-12))
        return np.concatenate([flat(mb.bins(np.log(sp + 1e-12)[:, None], self.sf)),
                               flat(mb.bins(np.log(curv + 1e-12)[:, None], self.sf)), disp, tort[:, None]], 1)


# 17 ---------------------------------------------------------------------------------------------------
def persistence_1d(f):
    n = len(f)
    parent = -np.ones(n, int)
    birth = np.empty(n)
    out = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in np.argsort(f, kind="stable"):
        parent[i], birth[i] = i, f[i]
        for j in (i - 1, i + 1):
            if 0 <= j < n and parent[j] != -1:
                ri, rj = find(i), find(j)
                if ri != rj:
                    if birth[ri] < birth[rj]:
                        ri, rj = rj, ri
                    if f[i] - birth[ri] > 0:
                        out.append(f[i] - birth[ri])
                    parent[ri] = rj
    return np.sort(out)[::-1]


class Topology(T2):
    def transform(self, Z, block=None):
        D = mb.bins(Z, self.sf, 0.02)
        F = np.zeros((len(Z), Z.shape[1], 2, 5))
        for i in range(len(Z)):
            for k in range(Z.shape[1]):
                for s, f in enumerate((D[i, k], -D[i, k])):
                    p = persistence_1d(f)
                    top = np.r_[p[:3], np.zeros(max(0, 3 - len(p)))]
                    F[i, k, s] = [*top, p.sum(), (p > 0.5).sum()]
        return flat(F)


# 18 ---------------------------------------------------------------------------------------------------
class Sheaf(T2):
    def fit(self, Z, y, block=None):
        D = mb.bins(Z, self.sf, 0.05)
        X0 = D[..., :-1].transpose(0, 2, 1).reshape(-1, D.shape[1])
        X1 = D[..., 1:].transpose(0, 2, 1).reshape(-1, D.shape[1])
        self.A = np.linalg.solve(X0.T @ X0 + 1e-3 * len(X0) * np.eye(X0.shape[1]), X0.T @ X1).T
        return self

    def transform(self, Z, block=None):
        D = mb.bins(Z, self.sf, 0.05)
        R = D[..., 1:] - np.einsum("jk,nkt->njt", self.A, D[..., :-1])
        e = np.log((R ** 2).sum(1) + 1e-12)
        return np.concatenate([e, flat(R)], 1)


# 19 ---------------------------------------------------------------------------------------------------
def trial_cov(Z):
    Zc = Z - Z.mean(-1, keepdims=True)
    return np.einsum("nkt,njt->nkj", Zc, Zc) / Z.shape[-1]


class GenEigen(T2):
    uses_labels = True

    def fit(self, Z, y, block=None):
        C = trial_cov(Z)
        Ct = C.mean(0) + 1e-6 * np.eye(C.shape[1])
        W = []
        for c in np.unique(y):
            _, V = eigh(C[y == c].mean(0), Ct)
            W.append(np.c_[V[:, :2], V[:, -2:]])
        self.W = np.concatenate(W, 1)
        return self

    def transform(self, Z, block=None):
        return np.log(np.einsum("nkt,kf->nft", Z, self.W).var(-1) + 1e-12)


# 20 ---------------------------------------------------------------------------------------------------
def mp_clean(C, T):
    w, V = np.linalg.eigh(C)
    k = C.shape[-1]
    edge = w.mean(-1, keepdims=True) * (1 + np.sqrt(k / T)) ** 2
    noise = w < edge
    fill = np.where(noise, w, 0).sum(-1, keepdims=True) / np.maximum(noise.sum(-1, keepdims=True), 1)
    w = np.where(noise, fill, w)
    return np.einsum("nkr,nr,njr->nkj", V, w, V)


class RandomMatrix(T2):
    def fit(self, Z, y, block=None):
        self.ts = TangentSpace().fit(mp_clean(trial_cov(Z), Z.shape[-1]))
        return self

    def transform(self, Z, block=None):
        return self.ts.transform(mp_clean(trial_cov(Z), Z.shape[-1]))


# 21 ---------------------------------------------------------------------------------------------------
def kr(U, V):
    return (U[:, None, :] * V[None, :, :]).reshape(-1, U.shape[1])


class TensorCP(T2):
    R = 10

    def fit(self, Z, y, block=None):
        X = mb.bins(Z, self.sf, 0.025)
        n, k, t = X.shape
        rng = np.random.default_rng(0)
        B, C = rng.standard_normal((k, self.R)), rng.standard_normal((t, self.R))
        for _ in range(30):
            A = X.reshape(n, -1) @ kr(B, C) @ np.linalg.pinv((B.T @ B) * (C.T @ C))
            B = X.transpose(1, 0, 2).reshape(k, -1) @ kr(A, C) @ np.linalg.pinv((A.T @ A) * (C.T @ C))
            B /= np.linalg.norm(B, axis=0) + 1e-12
            C = X.transpose(2, 0, 1).reshape(t, -1) @ kr(A, B) @ np.linalg.pinv((A.T @ A) * (B.T @ B))
            C /= np.linalg.norm(C, axis=0) + 1e-12
        self.B, self.C = B, C
        return self

    def transform(self, Z, block=None):
        X = mb.bins(Z, self.sf, 0.025)
        return X.reshape(len(X), -1) @ kr(self.B, self.C) @ np.linalg.pinv((self.B.T @ self.B) * (self.C.T @ self.C))


# 22 ---------------------------------------------------------------------------------------------------
class CompressedSensing(T2):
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
        sc = SparseCoder(dictionary=D, transform_algorithm="omp", transform_n_nonzero_coefs=8)
        return flat(sc.transform(Z.reshape(-1, L)).reshape(len(Z), -1))


# 23 ---------------------------------------------------------------------------------------------------
class ConvexInvariance(T2):
    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.mu = F.mean(0)
        M = np.stack([F[block == b].mean(0) - self.mu for b in np.unique(block)])
        r = max(1, min(5, len(M) - 1))
        self.U = np.linalg.svd(M, full_matrices=False)[2][:r].T
        return self

    def transform(self, Z, block=None):
        F = flat(mb.bins(Z, self.sf)) - self.mu
        return F - (F @ self.U) @ self.U.T


# 24 ---------------------------------------------------------------------------------------------------
class LowRank(T2):
    def transform(self, Z, block=None):
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        beta = Z.shape[1] / Z.shape[2]
        omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
        s = np.where(s > omega * np.median(s, axis=1, keepdims=True), s, 0)
        return flat(mb.bins(np.einsum("nkr,nr,nrt->nkt", U, s, Vt), self.sf))


# 25 ---------------------------------------------------------------------------------------------------
def inv_sqrt(C):
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-10))) @ V.T


class Procrustes(T2):
    def transform(self, Z, block=None):
        block = np.zeros(len(Z)) if block is None else block
        out = np.empty_like(Z)
        for b in np.unique(block):
            m = block == b
            out[m] = np.einsum("jk,nkt->njt", inv_sqrt(trial_cov(Z[m]).mean(0)), Z[m])
        return flat(mb.bins(out, self.sf))


# 26 ---------------------------------------------------------------------------------------------------
class Shrinkage(T2):
    def fit(self, Z, y, block=None):
        self.m = Z.mean(0)
        self.s2 = ((Z - self.m) ** 2).mean()
        return self

    def transform(self, Z, block=None):
        D = Z - self.m
        p = D[0].size
        f = np.clip(1 - (p - 2) * self.s2 / ((D ** 2).sum((1, 2)) + 1e-12), 0, None)
        return flat(mb.bins(self.m + f[:, None, None] * D, self.sf))


# 27 ---------------------------------------------------------------------------------------------------
class BayesHierarchical(T2):
    uses_labels = True

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.pca = PCA(min(40, F.shape[1], len(F) - 1)).fit(F)
        G = self.pca.transform(F)
        self.cls = np.unique(y)
        mu = np.stack([G[y == c].mean(0) for c in self.cls])
        nc = np.array([(y == c).sum() for c in self.cls])[:, None]
        s2 = np.mean(np.concatenate([(G[y == c] - mu[i]) ** 2 for i, c in enumerate(self.cls)]), 0)
        m = G.mean(0)
        tau2 = np.clip(mu.var(0) - s2 / nc.mean(), 0, None)
        k = tau2 / (tau2 + s2 / nc)
        self.mu = m + k * (mu - m)
        self.var = s2 + k * s2 / nc
        return self

    def transform(self, Z, block=None):
        G = self.pca.transform(flat(mb.bins(Z, self.sf)))
        return -0.5 * (((G[:, None] - self.mu[None]) ** 2 / self.var[None]) + np.log(self.var[None])).sum(-1)


# 28 ---------------------------------------------------------------------------------------------------
class LatentEM(T2):
    uses_labels = True
    S = 12  # +-300 ms at 40 Hz

    def segs(self, X):
        L = X.shape[-1]
        return np.stack([X[..., self.S + g:L - self.S + g] for g in range(-self.S, self.S + 1)], 1)

    def fit(self, Z, y, block=None):
        X = mb.bins(Z, self.sf, 0.025)
        self.cls = np.unique(y)
        self.mu, self.pi = [], []
        G = 2 * self.S + 1
        sig2 = X.var()
        for c in self.cls:
            Sg = self.segs(X[y == c])
            mu, pi = Sg[:, self.S].mean(0), np.full(G, 1 / G)
            for _ in range(5):
                ll = -((Sg - mu) ** 2).sum((2, 3)) / (2 * sig2) + np.log(pi)
                r = np.exp(ll - logsumexp(ll, 1, keepdims=True))
                mu = np.einsum("ng,ngkt->kt", r, Sg) / len(Sg)
                pi = r.mean(0) + 1e-6
            self.mu.append(mu)
            self.pi.append(pi / pi.sum())
        self.sig2 = sig2
        return self

    def transform(self, Z, block=None):
        Sg = self.segs(mb.bins(Z, self.sf, 0.025))
        return np.stack([logsumexp(-((Sg - mu) ** 2).sum((2, 3)) / (2 * self.sig2) + np.log(pi), 1)
                         for mu, pi in zip(self.mu, self.pi)], 1)


# 29 ---------------------------------------------------------------------------------------------------
class HMM(T2):
    S = 5

    def frames(self, Z):
        return mb.bins(Z, self.sf, 0.05).transpose(0, 2, 1)

    def loglik(self, X):
        return -0.5 * (((X[..., None, :] - self.mu) ** 2 / self.var).sum(-1) + np.log(2 * np.pi * self.var).sum(-1))

    def fb(self, X):
        L = self.loglik(X)
        n, T, S = L.shape
        lA = np.log(self.A + 1e-300)
        la = np.empty_like(L)
        la[:, 0] = np.log(self.pi + 1e-300) + L[:, 0]
        for t in range(1, T):
            la[:, t] = logsumexp(la[:, t - 1][:, :, None] + lA[None], 1) + L[:, t]
        lb = np.zeros_like(L)
        for t in range(T - 2, -1, -1):
            lb[:, t] = logsumexp(lA[None] + (L[:, t + 1] + lb[:, t + 1])[:, None, :], 2)
        ll = logsumexp(la[:, -1], 1)
        g = np.exp(la + lb - ll[:, None, None])
        xi = np.zeros((n, S, S))
        for t in range(T - 1):
            xi += np.exp(la[:, t][:, :, None] + lA[None] + (L[:, t + 1] + lb[:, t + 1])[:, None, :] - ll[:, None, None])
        return g, xi

    def fit(self, Z, y, block=None):
        X = self.frames(Z)
        F = X.reshape(-1, X.shape[-1])
        rng = np.random.default_rng(0)
        sub = F[rng.choice(len(F), min(len(F), 20000), replace=False)]
        self.mu = KMeans(self.S, n_init=3, random_state=0).fit(sub).cluster_centers_
        self.var = np.tile(F.var(0), (self.S, 1))
        self.pi = np.full(self.S, 1 / self.S)
        self.A = 0.8 * np.eye(self.S) + 0.2 / self.S
        for _ in range(10):
            g, xi = self.fb(X)
            w = g.reshape(-1, self.S)
            self.pi = g[:, 0].mean(0)
            xs = xi.sum(0)
            self.A = xs / xs.sum(1, keepdims=True)
            ws = w.sum(0)[:, None] + 1e-12
            self.mu = w.T @ F / ws
            self.var = w.T @ F ** 2 / ws - self.mu ** 2 + 1e-3
        return self

    def transform(self, Z, block=None):
        g, xi = self.fb(self.frames(Z))
        occ = mb.bins(g.transpose(0, 2, 1), 20.0, 0.25)
        return np.concatenate([flat(occ), flat(xi)], 1)


# 30 ---------------------------------------------------------------------------------------------------
class GaussianProcess(T2):
    def fit(self, Z, y, block=None):
        L = Z.shape[-1]
        t = np.arange(L) / self.sf
        R = Z.reshape(-1, L)
        R = R[np.random.default_rng(0).choice(len(R), min(len(R), 500), replace=False)]
        R = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-12)
        best = None
        for ell in (0.02, 0.05, 0.1, 0.2):
            K = np.exp(-0.5 * ((t[:, None] - t[None]) / ell) ** 2)
            for nr in (0.1, 0.5, 1.0, 2.0):
                Ky = (K + nr * np.eye(L)) / (1 + nr)
                c = np.linalg.cholesky(Ky + 1e-8 * np.eye(L))
                a = np.linalg.solve(c, R.T)
                ml = -0.5 * (a ** 2).sum() - len(R) * np.log(np.diag(c)).sum()
                if best is None or ml > best[0]:
                    best = (ml, K, nr)
        _, K, nr = best
        self.P = K @ np.linalg.inv(K + nr * np.eye(L))
        return self

    def transform(self, Z, block=None):
        return flat(mb.bins(Z @ self.P.T, self.sf))


TRANSFORMS = {"reference_bins": Reference, "manifold_geometry": Manifold, "topology": Topology, "sheaf": Sheaf,
              "generalised_eigen": GenEigen, "random_matrix": RandomMatrix, "tensor_cp": TensorCP,
              "compressed_sensing": CompressedSensing, "convex_invariance": ConvexInvariance,
              "low_rank": LowRank, "procrustes": Procrustes, "shrinkage": Shrinkage,
              "bayes_hierarchical": BayesHierarchical, "latent_em": LatentEM, "hmm": HMM,
              "gaussian_process": GaussianProcess}


def features(cls, sf, Ztr, ytr, btr, Zte):
    if not cls.uses_labels:
        t = cls(sf).fit(Ztr, ytr, btr)
        return t.transform(Ztr, btr), ytr, t.transform(Zte)
    ub = np.unique(btr)
    half = np.isin(btr, ub[::2])
    Ftr, Fte = None, []
    for h in (half, ~half):
        t = cls(sf).fit(Ztr[h], ytr[h], btr[h])
        F = t.transform(Ztr[~h], btr[~h])
        if Ftr is None:
            Ftr = np.empty((len(ytr), F.shape[1]))
        Ftr[~h] = F
        Fte.append(t.transform(Zte))
    return Ftr, ytr, np.mean(Fte, 0)


def probe(X, y, block, sf, names):
    out = {n: [] for n in names}
    for b in np.unique(block):
        tr, te = block != b, block == b
        if not np.isin(y[te], y[tr]).all():
            continue
        prep = mb.Prep().fit(X[tr])
        Ztr, Zte = prep.transform(X[tr]), prep.transform(X[te])
        for n in names:
            try:
                bits = ip.info_bits(*features(TRANSFORMS[n], sf, Ztr, y[tr], block[tr], Zte), y[te], block[tr])
            except Exception as e:  # noqa: BLE001
                print("FAILED", n, repr(e)[:200], flush=True)
                bits = np.nan
            out[n].append((te.sum(), bits))
    res = {}
    for n, v in out.items():
        v = [(w, b) for w, b in v if np.isfinite(b)]
        res[n] = float(np.average([b for _, b in v], weights=[w for w, _ in v])) if v else np.nan
    return res


def one(path, window, t0, t1, names):
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    r = probe(X, y, block, sf, names)
    print(path.stem, window, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return [dict(participant=path.stem, window=window, tf=k, bits=v) for k, v in r.items()]


def selftest(jobs, names):
    kinds = ["null", "locked", "jitter", "power"]
    res = Parallel(n_jobs=jobs)(delayed(lambda k, s: dict(signal=k, **probe(*ip.synth(k, s), names)))(k, s)
                                for k in kinds for s in range(3))
    df = pd.DataFrame(res).groupby("signal", sort=False).mean().T
    pd.set_option("display.width", 200)
    print("decodable information, bits (mean of 3 synthetic participants); max log2(6) = 2.585\n")
    print(df[kinds].round(3).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path, nargs="?")
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--windows", nargs="+")
    ap.add_argument("--transforms", default="all")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    names = list(TRANSFORMS) if a.transforms == "all" else ["reference_bins"] + a.transforms.split(",")
    if a.selftest:
        selftest(a.jobs, names)
        return
    win = {w.split("=")[0]: tuple(float(v) for v in w.split("=")[1].split(":")) for w in a.windows}
    rows = sum(Parallel(n_jobs=a.jobs)(delayed(one)(p, w, *win[w], names)
                                       for p in sorted(a.epochs.glob("sub-*.npz")) for w in win), [])
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    s = pw.summarise(df)
    s.to_csv(a.out.with_name(a.out.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    for w in win:
        print("\n==", w)
        print(s[s.window == w].sort_values("gain", ascending=False).drop(columns="window").round(4)
              .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
