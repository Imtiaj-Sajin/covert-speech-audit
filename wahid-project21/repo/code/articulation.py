"""Articulation subspace (v6, Section III-C), fitted on training data only.

Spatial filters W solve  C_ovt w = lambda C_base w,  where C_ovt is the mean sensor covariance in
the overt-naming window and C_base the mean covariance of a reference condition. The default
reference is the silent-naming window of the same training trials: both steps retrieve the same
word, so the contrast isolates articulation and auditory feedback. (Alternatives checked on the data:
the -0.5-0 s pre-picture interval contains the previous trial's overt speech, and inter-block pauses
are 1.5-8x noisier than trials with 40-75% rejected, giving unstable k.)
The k filters with the largest lambda capture activity that rises most during speaking. k is the
number of eigenvalues above the 95th percentile of the largest eigenvalue obtained after randomly
swapping overt and rest labels. Every window is cleaned with  X_hat = (I - A_k W_k^T) X.
"""
import numpy as np
from scipy.linalg import eigh

N_PERM = 200
RIDGE = 1e-6


def _mean_cov(X):
    Xc = X - X.mean(axis=-1, keepdims=True)
    return np.einsum("nct,ndt->cd", Xc, Xc) / (Xc.shape[0] * Xc.shape[-1])


def _geig(C_a, C_b):
    reg = RIDGE * np.trace(C_b) / len(C_b)
    vals, vecs = eigh(C_a, C_b + reg * np.eye(len(C_b)))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


class ArticulationSubspace:
    def __init__(self, n_perm=N_PERM, seed=0):
        self.n_perm = n_perm
        self.seed = seed

    def fit(self, X_overt, X_rest):
        """X_overt: (trials, channels, times); X_rest: (segments, channels, times), same length."""
        C_o, C_b = _mean_cov(X_overt), _mean_cov(X_rest)
        self.eigvals, W = _geig(C_o, C_b)

        rng = np.random.RandomState(self.seed)
        # Per-trial covariances are computed once; the mean covariance of any label permutation is
        # then just an average of these (identical to recomputing it, and far faster).
        pooled = np.concatenate([X_overt, X_rest]).astype(np.float64)
        pooled = pooled - pooled.mean(axis=-1, keepdims=True)
        trial_cov = np.einsum("nct,ndt->ncd", pooled, pooled) / pooled.shape[-1]
        n_o = len(X_overt)
        null_max = []
        for _ in range(self.n_perm):
            idx = rng.permutation(len(pooled))
            v, _ = _geig(trial_cov[idx[:n_o]].mean(0), trial_cov[idx[n_o:]].mean(0))
            null_max.append(v[0])
        self.threshold = np.percentile(null_max, 95)
        self.k = int(np.sum(self.eigvals > self.threshold))

        W_k = W[:, :self.k]
        if self.k:
            A_k = C_b @ W_k @ np.linalg.inv(W_k.T @ C_b @ W_k)
            self.projector = np.eye(len(C_b)) - A_k @ W_k.T
        else:
            self.projector = np.eye(len(C_b))
        self.filters, self.patterns = W_k, (A_k if self.k else np.zeros((len(C_b), 0)))
        return self

    def transform(self, X):
        return np.einsum("cd,ndt->nct", self.projector, X).astype(X.dtype)

    def components(self, X):
        """Activity of the articulation components themselves (for the articulation check)."""
        return np.einsum("ck,nct->nkt", self.filters, X).astype(X.dtype)
