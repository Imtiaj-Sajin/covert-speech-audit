"""Information probe, round 3: fields 31-50 that can be written as transforms, scored by the same probe
(code/info_probe.py; runner and cross-fitting from code/info_probe2.py).

    32 extreme_value        block maxima/minima (250 ms) of each component and of its envelope
    34 causal_adjustment    bins with within-block trial-position drift (quadratic) regressed out
    35 mutual_information   the 40 bin features with the highest mutual information with the label
    36 rate_distortion      soft vector quantisation: distances to a 32-word k-means codebook
    37 channel_capacity     Fourier cells with the highest log2(1 + SNR) (bias-corrected object SNR)
    38 synergy              pairwise products of 8 components in 250 ms bins (second-order interactions)
    39 transfer_entropy     per-trial linear Granger (VAR(1)) coupling matrix of 8 components
    40 recurrence           recurrence rate, determinism and recurrence profile of the state trajectory
    41 koopman_dmd          per-trial DMD eigenvalues (log modulus, frequency) of 8 components
    42 synchronisation      phase-locking values between 8 components in theta, alpha and beta
    43 stochastic_resonance dithered threshold detector, P(feature + noise > threshold), on bins
    44 kalman_observability Kalman/RTS-smoothed states of a VAR(1) model, then bins
    48 ica                  FastICA sources: bins and log variance
    50 bispectrum           time-shift-invariant bispectrum magnitudes and phases (8 components, <= 12 Hz)
Not transforms here: 31 (covered by 26-27), 33 (Holm/FDR already used), 45-47 (need sensor positions or a
head model), 49 (a learning-curve analysis, not a feature map).

    python code/info_probe3.py --selftest --jobs 12
    python code/info_probe3.py EPOCHS OUT.csv --windows picture=0:2 silent=4:6 --jobs 8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import hilbert
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import FastICA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

import info_probe as ip
import info_probe2 as ip2
import math_battery as mb
import probe_windows as pw

T2, flat = ip2.T2, ip2.flat
K8 = 20


def frames(Z, sf, w=0.02):
    return mb.bins(Z[:, :K8], sf, w)


def var1(X, lam=1e-3):
    """Per-trial VAR(1) coefficients: X (n, k, t) -> A (n, k, k) with x(t+1) ~ A x(t)."""
    X0, X1 = X[..., :-1], X[..., 1:]
    G = np.einsum("nkt,njt->nkj", X0, X0)
    G += lam * np.trace(G, axis1=1, axis2=2)[:, None, None] / X.shape[1] * np.eye(X.shape[1])
    return np.einsum("nkt,njt->nkj", X1, X0) @ np.linalg.inv(G)


class ExtremeValue(T2):
    def transform(self, Z, block=None):
        n = max(1, int(round(0.25 * self.sf)))
        m = Z.shape[-1] // n
        Zb = Z[..., :m * n].reshape(*Z.shape[:2], m, n)
        E = np.abs(hilbert(Z, axis=-1))[..., :m * n].reshape(*Z.shape[:2], m, n)
        return np.concatenate([flat(np.log(E.max(-1) + 1e-12)), flat(Zb.max(-1)), flat(Zb.min(-1))], 1)


def position(block, n):
    block = np.zeros(n) if block is None else block
    pos = np.empty(n)
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        pos[idx] = np.linspace(-1, 1, len(idx)) if len(idx) > 1 else 0
    return np.c_[np.ones(n), pos, pos ** 2]


class CausalAdjustment(T2):
    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.beta = np.linalg.lstsq(position(block, len(Z)), F, rcond=None)[0]
        return self

    def transform(self, Z, block=None):
        return flat(mb.bins(Z, self.sf)) - position(block, len(Z)) @ self.beta


class MutualInformation(T2):
    uses_labels = True

    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.idx = np.argsort(mutual_info_classif(F, y, random_state=0))[::-1][:40]
        return self

    def transform(self, Z, block=None):
        return flat(mb.bins(Z, self.sf))[:, self.idx]


class RateDistortion(T2):
    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.sc = StandardScaler().fit(F)
        self.km = KMeans(min(32, len(F) // 4), n_init=3, random_state=0).fit(self.sc.transform(F))
        return self

    def transform(self, Z, block=None):
        return -self.km.transform(self.sc.transform(flat(mb.bins(Z, self.sf))))


class ChannelCapacity(T2):
    uses_labels = True

    def fit(self, Z, y, block=None):
        F = np.fft.rfft(Z, axis=-1)
        cls = np.unique(y)
        mu = np.stack([F[y == c].mean(0) for c in cls])
        N = np.mean(np.concatenate([np.abs(F[y == c] - mu[i]) ** 2 for i, c in enumerate(cls)]), 0)
        nc = np.mean([(y == c).sum() for c in cls])
        S = np.clip((np.abs(mu - mu.mean(0)) ** 2).mean(0) - N / nc, 0, None)
        cap = np.log2(1 + S / (N + 1e-30)).ravel()
        self.idx = np.argsort(cap)[::-1][:60]
        return self

    def transform(self, Z, block=None):
        F = np.fft.rfft(Z, axis=-1).reshape(len(Z), -1)[:, self.idx]
        return np.c_[F.real, F.imag]


class Synergy(T2):
    def transform(self, Z, block=None):
        B = mb.bins(Z[:, :K8], self.sf, 0.25)
        i, j = np.triu_indices(K8, 1)
        return flat(B[:, i] * B[:, j])


class TransferEntropy(T2):
    def transform(self, Z, block=None):
        return flat(var1(frames(Z, self.sf)))


class Recurrence(T2):
    def fit(self, Z, y, block=None):
        X = frames(Z, self.sf).transpose(0, 2, 1)
        D = np.linalg.norm(X[:, :, None] - X[:, None], axis=-1)
        self.eps = np.percentile(D, 20)
        return self

    def transform(self, Z, block=None):
        X = frames(Z, self.sf).transpose(0, 2, 1)
        R = np.linalg.norm(X[:, :, None] - X[:, None], axis=-1) < self.eps
        rr = R.mean((1, 2))
        diag = R[:, 1:, 1:] & R[:, :-1, :-1]
        det = diag.mean((1, 2)) / (rr + 1e-12)
        prof = mb.bins(R.mean(2)[:, None].astype(float), 50.0, 0.25)[:, 0]
        return np.c_[rr, det, prof]


class KoopmanDMD(T2):
    def transform(self, Z, block=None):
        lam = np.linalg.eigvals(var1(frames(Z, self.sf)))
        order = np.argsort(-np.abs(lam), axis=1)
        lam = np.take_along_axis(lam, order, 1)
        return np.c_[np.log(np.abs(lam) + 1e-12), np.abs(np.angle(lam))]


class Synchronisation(T2):
    BANDS = ((4, 8), (8, 13), (13, 30))

    def transform(self, Z, block=None):
        X = Z[:, :K8]
        F = np.fft.fft(X, axis=-1)
        f = np.abs(np.fft.fftfreq(X.shape[-1], 1 / self.sf))
        i, j = np.triu_indices(K8, 1)
        out = []
        for lo, hi in self.BANDS:
            if lo >= self.sf / 2:
                continue
            ph = np.angle(hilbert(np.real(np.fft.ifft(F * ((f >= lo) & (f < hi)), axis=-1)), axis=-1))
            out.append(np.abs(np.exp(1j * (ph[:, i] - ph[:, j])).mean(-1)))
        return np.concatenate(out, 1)


class StochasticResonance(T2):
    def fit(self, Z, y, block=None):
        F = flat(mb.bins(Z, self.sf))
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-12
        return self

    def transform(self, Z, block=None):
        F = flat(mb.bins(Z, self.sf))
        return norm.cdf((F - self.mu - self.sd) / self.sd)


class KalmanObservability(T2):
    def fit(self, Z, y, block=None):
        X = frames(Z, self.sf)
        X0 = X[..., :-1].transpose(0, 2, 1).reshape(-1, K8)
        X1 = X[..., 1:].transpose(0, 2, 1).reshape(-1, K8)
        self.A = np.linalg.lstsq(X0, X1, rcond=None)[0].T
        E = X1 - X0 @ self.A.T
        self.Q = np.cov(E.T)
        self.R = 0.5 * self.Q
        self.P0 = np.cov(X0.T)
        return self

    def transform(self, Z, block=None):
        X = frames(Z, self.sf)
        n, k, T = X.shape
        A, Q, R = self.A, self.Q, self.R
        m, P = np.zeros((n, k)), self.P0
        ms, Ps, mp, Pp = [], [], [], []
        for t in range(T):
            if t:
                m, P = m @ A.T, A @ P @ A.T + Q
            mp.append(m)
            Pp.append(P)
            Kg = P @ np.linalg.inv(P + R)
            m = m + (X[..., t] - m) @ Kg.T
            P = (np.eye(k) - Kg) @ P
            ms.append(m)
            Ps.append(P)
        sm = [ms[-1]]
        for t in range(T - 2, -1, -1):
            J = Ps[t] @ A.T @ np.linalg.inv(Pp[t + 1])
            sm.append(ms[t] + (sm[-1] - mp[t + 1]) @ J.T)
        S = np.stack(sm[::-1], -1)
        return flat(mb.bins(S, 50.0, 0.1))


class ICA(T2):
    def fit(self, Z, y, block=None):
        F = Z.transpose(0, 2, 1).reshape(-1, Z.shape[1])
        idx = np.random.default_rng(0).choice(len(F), min(len(F), 50000), replace=False)
        self.ica = FastICA(Z.shape[1], random_state=0, max_iter=400, whiten="unit-variance").fit(F[idx])
        return self

    def transform(self, Z, block=None):
        S = self.ica.transform(Z.transpose(0, 2, 1).reshape(-1, Z.shape[1])).reshape(len(Z), Z.shape[2], -1)
        S = S.transpose(0, 2, 1)
        return np.c_[flat(mb.bins(S, self.sf)), np.log(S.var(-1) + 1e-12)]


class Bispectrum(T2):
    def transform(self, Z, block=None):
        X = Z[:, :K8]
        L = X.shape[-1]
        F = np.fft.rfft(X * np.hanning(L), axis=-1)
        f = np.fft.rfftfreq(L, 1 / self.sf)
        edges = np.arange(1, 13)
        Bd = np.stack([F[..., (f >= a) & (f < a + 1)].mean(-1) for a in edges], -1)
        p1, p2 = np.array([(a, b) for a in range(len(edges)) for b in range(a, len(edges)) if a + b + 1 < len(edges)]).T
        B = Bd[..., p1] * Bd[..., p2] * np.conj(Bd[..., p1 + p2 + 1])
        return np.c_[flat(np.log(np.abs(B) + 1e-12)), flat(np.cos(np.angle(B))), flat(np.sin(np.angle(B)))]


NEW = {"extreme_value": ExtremeValue, "causal_adjustment": CausalAdjustment,
       "mutual_information": MutualInformation, "rate_distortion": RateDistortion,
       "channel_capacity": ChannelCapacity, "synergy": Synergy, "transfer_entropy": TransferEntropy,
       "recurrence": Recurrence, "koopman_dmd": KoopmanDMD, "synchronisation": Synchronisation,
       "stochastic_resonance": StochasticResonance, "kalman_observability": KalmanObservability,
       "ica": ICA, "bispectrum": Bispectrum}
ip2.TRANSFORMS.update(NEW)
NAMES = ["reference_bins"] + list(NEW)


def selftest_one(kind, seed, names):
    """Module-level so that parallel workers import this module (and so register NEW)."""
    return dict(signal=kind, **ip2.probe(*ip.synth(kind, seed), names))


def run_one(path, window, t0, t1, names):
    return ip2.one(path, window, t0, t1, names)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path, nargs="?")
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--windows", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    import info_probe3 as me
    if a.selftest:
        kinds = ["null", "locked", "jitter", "power"]
        res = Parallel(n_jobs=a.jobs)(delayed(me.selftest_one)(k, s, NAMES) for k in kinds for s in range(3))
        df = pd.DataFrame(res).groupby("signal", sort=False).mean().T
        pd.set_option("display.width", 200)
        print(df[kinds].round(3).to_string(), flush=True)
        return
    win = {w.split("=")[0]: tuple(float(v) for v in w.split("=")[1].split(":")) for w in a.windows}
    rows = sum(Parallel(n_jobs=a.jobs)(delayed(me.run_one)(p, w, *win[w], NAMES)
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
