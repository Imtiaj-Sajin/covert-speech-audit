"""Forward model v6: the full Gaussian forward model, mean AND covariance.

Fault found in v5 (layer audit, overt speech): v5 keeps only the phase-locked mean waveform below 25 Hz
(decimation to 50 Hz). Under the generative model

    x_i(t) = A m_w(t) + B_w s_i(t) + n_i(t),     s_i non-phase-locked, class-specific power,

the word also changes the second moment of the data, Sigma_w(f) = B_w Lambda_w(f) B_w' + Sigma_n(f),
in every frequency band f. v5 discards this term completely. For a Gaussian process the sufficient
statistics are the mean and the covariance, so a decoder that loses no information under the model
must use both. Three properties of Gaussian processes make the full likelihood tractable:

  1. the sample mean and the sample covariance are independent given the class, so the evoked
     log-likelihood and the covariance log-likelihood add;
  2. non-overlapping frequency bands of a stationary process are asymptotically independent, so the
     covariance log-likelihoods of different bands add;
  3. the band-limited sample covariance over L seconds is Wishart with nu = 2 B L degrees of freedom
     (B = bandwidth), so each band's evidence has a known scale; nothing is tuned.

Per band the covariance term is the exact Wishart log-likelihood
    log p(C | w) = -nu/2 [ log det S_w + tr(S_w^{-1} C) ] + const,
evaluated in a k-dimensional subspace that maximises the class divergence of the second moment
(top eigenvectors of sum_w (M_w - I)^2 after whitening by the pooled covariance, the second-order
analogue of the v5 projection), with S_w the conjugate inverse-Wishart posterior mean around the pooled
covariance (prior dof k + 2; no tuning).

Usage:
    python -W ignore code/forward_v6.py EPOCHS OUT.csv --window 6:8 --rest separate [--dev]
"""
import argparse
import glob
import os
from pathlib import Path

os.environ.setdefault("FV4_COMB", "top")
os.environ.setdefault("FV4_TOPN", "3")

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

import forward_decoder as fd
import forward_v4 as v4

K_EVOKED = 16
K_COV = int(os.environ.get("FV6_KCOV", 8))
NSUB = int(os.environ.get("FV6_NSUB", 2))
WEIGHTED = os.environ.get("FV6_WEIGHTED", "1") == "1"
NU_EFF = os.environ.get("FV6_NUEFF", "1") == "1"
BANDS6 = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45), (55, 95)]


def band_covs(X, times, t0, t1, band, nsub):
    """sample covariance of the band-passed data in nsub equal sub-windows: (n, nsub, ch, ch)."""
    fs = 1 / np.median(np.diff(times))
    hi = min(band[1], 0.45 * fs)
    sos = butter(4, [band[0], hi], btype="band", fs=fs, output="sos")
    m = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    out = []
    for i in range(0, len(X), 50):                       # chunks keep memory low
        Y = sosfiltfilt(sos, X[i:i + 50].astype(np.float64), axis=-1)[..., m]
        L = Y.shape[-1] // nsub
        Y = Y[..., :L * nsub].reshape(len(Y), Y.shape[1], nsub, L).transpose(0, 2, 1, 3)
        out.append(np.einsum("nsct,nsdt->nscd", Y, Y) / L)
    C = np.concatenate(out)
    return C / np.trace(C.mean((0, 1))) * C.shape[-1], 2.0 * (hi - band[0]) * (L / fs)


def _isqrt(S):
    e, V = np.linalg.eigh(S)
    e = np.maximum(e, 1e-6 * e.max())
    return (V / np.sqrt(e)) @ V.T


class Wishart:
    """class-conditional Wishart likelihood in a divergence-maximising subspace."""

    def __init__(self, nu, k):
        self.nu, self.k = nu, k

    def fit(self, C, y):
        self.classes = np.unique(y)
        p = C.shape[-1]
        Cb = C.mean(0)
        Cb = Cb + 1e-3 * np.trace(Cb) / p * np.eye(p)
        self.W = _isqrt(Cb)
        Cw = self.W @ C @ self.W
        M = np.stack([Cw[y == c].mean(0) for c in self.classes])
        D = sum((Mi - np.eye(p)) @ (Mi - np.eye(p)) for Mi in M)
        _, V = np.linalg.eigh(D)
        self.V = V[:, -self.k:]
        k = self.k
        # effective degrees of freedom by moment matching: for a Wishart, Var(C_jj) = 2 S_jj^2 / nu.
        # Trial-to-trial power fluctuations make the real spread larger than sampling alone, so the
        # nominal nu = 2BL overstates the evidence; nu_eff is measured on the training trials.
        Cp = np.einsum("pk,npq,ql->nkl", self.V, Cw, self.V)
        dj = np.einsum("nkk->nk", Cp)
        r = []
        for c in self.classes:
            dc = dj[y == c]
            r.append(2 * dc.mean(0) ** 2 / (dc.var(0, ddof=1) + 1e-12))
        if NU_EFF:
            self.nu = float(min(self.nu, np.median(np.concatenate(r))))
        nu0 = k + 2.0
        self.S_inv, self.logdet = [], []
        for c, Mi in zip(self.classes, M):
            Np = (y == c).sum() * self.nu
            S = (nu0 * np.eye(k) + Np * (self.V.T @ Mi @ self.V)) / (nu0 + Np)
            self.S_inv.append(np.linalg.inv(S))
            self.logdet.append(np.linalg.slogdet(S)[1])
        return self

    def loglik(self, C):
        Cp = self.V.T @ (self.W @ C @ self.W) @ self.V
        ll = np.stack([-0.5 * self.nu * (ld + np.einsum("ij,nji->n", Si, Cp))
                       for Si, ld in zip(self.S_inv, self.logdet)], axis=1)
        return ll


def cov_loglik(Cs, nus, y, tr, te, k):
    """summed Wishart log-likelihood over bands and sub-windows (independent by properties 2 and 3)."""
    total = 0.0
    for C, nu in zip(Cs, nus):
        for s in range(C.shape[1]):
            m = Wishart(nu, min(k, C.shape[-1])).fit(C[tr, s], y[tr])
            total = total + m.loglik(C[te, s])
    return total


def load(path, t0, t1, rest):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    X = X.astype(np.float32) if X.dtype == np.float16 else X
    fs = 1 / np.median(np.diff(times))
    S = fd.wave(X, times, t0, t1, 0.0)
    if rest == "separate":
        rt = np.arange(d["rest"].shape[-1]) / fs
        R = fd.wave(d["rest"], rt, rt[0], rt[-1] + 1e-6, 0.0)
    else:
        r0, r1 = (float(v) for v in rest.split(":"))
        R = fd.wave(X, times, r0, r1, 0.0)
    S = np.einsum("ij,njt->nit", fd.whitener(R), S)
    return X, y, block, times, S


def logpow_features(Cs, tr, y, k):
    """log-normal power model: trial power = class power x exp(noise), so the log-variances of the
    divergence-maximising components (fitted on training trials) are Gaussian with class means. Returns
    (n, n_bands * nsub * k) features."""
    F = []
    for C in Cs:
        for s in range(C.shape[1]):
            m = Wishart(1.0, min(k, C.shape[-1])).fit(C[tr, s], y[tr])
            Cp = np.einsum("pk,npq,ql->nkl", m.V, m.W @ C[:, s] @ m.W, m.V)
            dg = np.einsum("nkk->nk", Cp)
            # rank-deficient data (average reference, short sub-windows) can give a variance at or
            # numerically below 0; clip so the log stays finite (changes only cases that were NaN)
            F.append(np.log(np.maximum(dg, 1e-12 * np.abs(dg).mean()) + 1e-12))
    return np.concatenate(F, axis=1)


def lda_logp(F, y, tr, te):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit((F[tr] - mu) / sd, y[tr])
    return lda.predict_log_proba((F[te] - mu) / sd)


# ---------------------------------------------------------------- FROZEN_V6 (frozen 2026-12-05 before any test)
# evoked v5 expert + log-normal power expert (7 bands x NSUB=4 sub-windows x K=8 components), unweighted
# product of experts. Chosen on MEG overt development blocks only (evoked 27.2 -> 29.4 with equal weights).
def fit_predict_v6(S, Cs, y, block, tr, te):
    classes = np.unique(y[tr])
    _, ev, rel_e = v4.fit_predict(S, y, block, tr, te, min(16, S.shape[1]), return_ev=True)
    lpe = ev - logsumexp(ev, axis=1, keepdims=True)
    F = logpow_features(Cs, tr, y, 8)
    lpq = lda_logp(F, y, tr, te)
    if not WEIGHTED:
        return classes[(lpe + lpq).argmax(1)]
    # FROZEN_V6B: each expert is weighted by its held-out accuracy above chance on the training blocks
    # (inner leave-one-block-out), the same reliability rule v5 uses for time slices. rel_e is the mean
    # held-out accuracy above chance of the evoked slices v5 keeps.
    btr = block[tr]; ytr = y[tr]; hit = 0
    for b in np.unique(btr):
        itr = np.zeros(len(y), bool); ite = np.zeros(len(y), bool)
        idx = np.where(tr)[0]
        itr[idx[btr != b]] = True; ite[idx[btr == b]] = True
        Fi = logpow_features(Cs, itr, y, 8)
        hit += (classes[lda_logp(Fi, y, itr, ite).argmax(1)] == y[ite]).sum()
    rel_q = max(hit / tr.sum() - 1.0 / len(classes), 0.0)
    we, wq = (rel_e, rel_q) if rel_e + rel_q > 0 else (1.0, 1.0)
    return classes[(we * lpe + wq * lpq).argmax(1)]


def run_v6(path, t0, t1, rest):
    X, y, block, times, S = load(path, t0, t1, rest)
    Cs = [band_covs(X, times, t0, t1, b, 4)[0] for b in BANDS6]
    pred = np.empty_like(y)
    for b in np.unique(block):
        tr, te = block != b, block == b
        pred[te] = fit_predict_v6(S, Cs, y, block, tr, te)
    row = dict(participant=Path(path).stem, acc=float((pred == y).mean()),
               bacc=balanced_accuracy_score(y, pred), chance=1 / len(np.unique(y)), n=len(y))
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run_v6)(f, t0, t1, a.rest) for f in files))
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    p = ttest_1samp(df.bacc - df.chance, 0, alternative="greater").pvalue
    print(f"balanced {100 * df.bacc.mean():.1f}%  chance {100 * df.chance.mean():.1f}%  "
          f"above {(df.bacc > df.chance).sum()}/{len(df)}  p = {p:.3g}")


if __name__ == "__main__":
    main()


def broadband_cov(X, times, t0, t1, band=(1, 95)):
    C, _ = band_covs(X, times, t0, t1, band, 1)
    C = C[:, 0]
    p = C.shape[-1]
    return C + 1e-3 * np.trace(C.mean(0)) / p * np.eye(p)


def matlog_from_cov(C, tr):
    p = C.shape[-1]
    W = _isqrt(C[tr].mean(0))
    e, V = np.linalg.eigh(W @ C @ W)
    L = np.einsum("nij,nj,nkj->nik", V, np.log(np.maximum(e, 1e-10)), V)
    iu = np.triu_indices(p)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    return L[:, iu[0], iu[1]] * w


def matlog_features(X, times, t0, t1, tr, band=(1, 95)):
    """matrix-log-normal model: log(W C_i W) is Gaussian, W = pooled training covariance^-1/2.
    The multichannel generalisation of the log-normal power model; returns the upper triangle
    (off-diagonals x sqrt 2) of the matrix logarithm."""
    C, _ = band_covs(X, times, t0, t1, band, 1)
    C = C[:, 0]
    p = C.shape[-1]
    C = C + 1e-3 * np.trace(C.mean(0)) / p * np.eye(p)
    W = _isqrt(C[tr].mean(0))
    e, V = np.linalg.eigh(W @ C @ W)
    L = np.einsum("nij,nj,nkj->nik", V, np.log(np.maximum(e, 1e-10)), V)
    iu = np.triu_indices(p)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    return L[:, iu[0], iu[1]] * w
