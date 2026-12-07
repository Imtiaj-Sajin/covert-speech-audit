"""GPU (PyTorch) version of the information probe in code/info_probe.py.

Same mathematics as the scikit-learn probe: StandardScaler -> PCA(min(40, d, n - K - 1)) -> LDA with
Ledoit-Wolf shrinkage (solver lsqr, class covariances weighted by priors), temperature fitted
out-of-sample on two halves of the training blocks. Runs in float64 on CUDA when available.
`install()` replaces info_probe.info_bits so every transform in info_probe, info_probe2 and info_probe3
is scored by this version. `python code/gpu_probe.py` checks it against the scikit-learn probe.
"""
import time

import numpy as np
import torch

import os

DEV = torch.device(os.environ.get("CI_PROBE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
DT = torch.float64
MAX_DIM = 40
TEMPS = torch.exp(torch.linspace(np.log(0.2), np.log(5.0), 25, dtype=DT, device=DEV))


def _t(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=DT, device=DEV)


def _scaler(F):
    mu = F.mean(0)
    sd = F.std(0, unbiased=False)
    sd = torch.where(sd < 10 * torch.finfo(DT).eps, torch.ones_like(sd), sd)
    return mu, sd


def _ledoit_wolf(X):
    """sklearn.covariance.ledoit_wolf on X (centred here), shrunk covariance."""
    n, p = X.shape
    X = X - X.mean(0)
    emp = X.T @ X / n
    if p == 1:
        return emp
    X2 = X ** 2
    tr = X2.sum(0) / n
    mu = tr.sum() / p
    beta_ = (X2.T @ X2).sum()
    delta_ = ((X.T @ X) ** 2).sum() / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2 * mu * tr.sum() + p * mu ** 2) / p
    beta = torch.minimum(beta, delta)
    s = torch.where(beta == 0, torch.zeros_like(beta), beta / delta)
    return (1 - s) * emp + s * mu * torch.eye(p, dtype=DT, device=DEV)


def _lda_fit(A, k, K):
    """LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'): returns coef (K, p), intercept (K)."""
    n, p = A.shape
    counts = torch.bincount(k, minlength=K).to(DT)
    priors = counts / n
    means = torch.stack([A[k == c].mean(0) for c in range(K)])
    cov = torch.zeros(p, p, dtype=DT, device=DEV)
    for c in range(K):
        Xc = A[k == c]
        m, s = Xc.mean(0), Xc.std(0, unbiased=False)
        s = torch.where(s < 10 * torch.finfo(DT).eps, torch.ones_like(s), s)
        S = _ledoit_wolf((Xc - m) / s)
        cov += priors[c] * (s[:, None] * S * s[None, :])
    coef = torch.linalg.lstsq(cov, means.T, driver="gelsd" if DEV.type == "cpu" else None).solution.T
    icpt = -0.5 * (means * coef).sum(1) + torch.log(priors)
    return coef, icpt


def fit_probe(F, k, K):
    mu, sd = _scaler(F)
    A = (F - mu) / sd
    q = int(min(MAX_DIM, A.shape[1], A.shape[0] - K - 1))
    m = A.mean(0)
    _, _, Vh = torch.linalg.svd(A - m, full_matrices=False)
    V = Vh[:q].T
    coef, icpt = _lda_fit((A - m) @ V, k, K)
    return lambda G: (((G - mu) / sd - m) @ V) @ coef.T + icpt


def _log2_post(S, T):
    return torch.log_softmax(S / T, 1) / np.log(2)


def info_bits(Ftr, ytr, Fte, yte, btr):
    """Drop-in replacement for info_probe.info_bits (same arguments, same value)."""
    cls = np.unique(ytr)
    K = len(cls)
    k = torch.as_tensor(np.searchsorted(cls, ytr), device=DEV)
    kte = torch.as_tensor(np.searchsorted(cls, yte), device=DEV)
    Ftr, Fte = _t(Ftr), _t(Fte)
    ub = np.unique(btr)
    half = torch.as_tensor(np.isin(btr, ub[::2]), device=DEV)
    S = torch.empty(len(ytr), K, dtype=DT, device=DEV)
    for h in (half, ~half):
        S[~h] = fit_probe(Ftr[h], k[h], K)(Ftr[~h])
    idx = torch.arange(len(k), device=DEV)
    ce = torch.stack([-_log2_post(S, T)[idx, k].mean() for T in TEMPS])
    T = TEMPS[int(torch.argmin(ce))]
    L = _log2_post(fit_probe(Ftr, k, K)(Fte), T)
    return float(np.log2(K) + L[torch.arange(len(kte), device=DEV), kte].mean())


def install():
    import info_probe as ip
    ip.info_bits = info_bits
    return DEV


def _check():
    import info_probe as ip
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(12):
        n_blk, per, K = 8, 5, 6
        d = [10, 40, 200, 1200][trial % 4]
        y = np.tile(np.repeat(np.arange(K), per), n_blk)
        b = np.repeat(np.arange(n_blk), K * per)
        F = rng.standard_normal((len(y), d)) + 0.3 * trial / 12 * rng.standard_normal((K, d))[y]
        te = b == trial % n_blk
        a = ip.info_bits(F[~te], y[~te], F[te], y[te], b[~te])
        g = info_bits(F[~te], y[~te], F[te], y[te], b[~te])
        worst = max(worst, abs(a - g))
        print(f"d={d:5d}  sklearn {a:+.6f}  gpu {g:+.6f}  diff {abs(a - g):.2e}")
    print("max abs difference (bits):", worst, "| device:", DEV)
    F = rng.standard_normal((240, 1200))
    y = np.tile(np.repeat(np.arange(6), 5), 8)
    b = np.repeat(np.arange(8), 30)
    for name, fn in (("sklearn", ip.info_bits), ("gpu", info_bits)):
        t0 = time.time()
        for _ in range(10):
            fn(F[b != 0], y[b != 0], F[b == 0], y[b == 0], b[b != 0])
        print(f"{name}: {(time.time() - t0) / 10 * 1000:.0f} ms per call (d=1200)")


if __name__ == "__main__":
    _check()
