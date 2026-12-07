"""Fold-wise preprocessing (v6, Section III-B). Everything is fitted on training trials only.

    prep = FoldPrep().fit(X_train)       # bad channels, robust scaling, rejection threshold
    Xtr, keep_tr = prep.transform(X_train)
    Xte, keep_te = prep.transform(X_test)
"""
import numpy as np

WINDOWS = {"picture": (0.0, 2.0), "action": (2.0, 4.0), "silent": (4.0, 6.0), "overt": (6.0, 8.0),
           "baseline": (-0.5, 0.0)}
BAD_Z = 5.0
REJECT_MAD = 5.0


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def window(X, times, name):
    t0, t1 = WINDOWS[name]
    sel = (times >= t0) & (times < t1)
    return X[..., sel]


def _mad(x, axis=None):
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis, keepdims=True) * 1.4826


class FoldPrep:
    """Bad-channel removal, robust per-sensor scaling and peak-to-peak rejection."""

    def fit(self, X):
        var = np.array([X[:, c].astype(np.float64).var() for c in range(X.shape[1])])  # low memory
        live = var > 0  # flat channels are always bad
        lv = np.log(var[live])
        z = np.abs(lv - np.median(lv)) / _mad(lv).ravel()[0]
        self.good = np.zeros(X.shape[1], bool)
        self.good[np.flatnonzero(live)[z <= BAD_Z]] = True
        Xg = X[:, self.good]
        if len(Xg) > 2000:  # large datasets: robust statistics from a fixed random subset of trials
            Xg = Xg[np.random.RandomState(0).choice(len(Xg), 2000, replace=False)]
        self.center = np.median(Xg, axis=(0, 2))[None, :, None]
        q75, q25 = np.percentile(Xg, [75, 25], axis=(0, 2))
        self.scale = (q75 - q25)[None, :, None]
        ptp = self._ptp(self._scale(Xg))
        self.threshold = np.median(ptp) + REJECT_MAD * _mad(ptp).ravel()[0]
        return self

    def _scale(self, Xg):
        return (Xg - self.center) / self.scale

    @staticmethod
    def _ptp(Xs):
        return np.ptp(Xs, axis=2).max(axis=1)

    def transform(self, X):
        Xs = self._scale(X[:, self.good])
        keep = self._ptp(Xs) <= self.threshold
        return Xs.astype(np.float32), keep


def bin_time(X, sfreq, bin_s=0.1):
    """Average consecutive samples into bins (trials, channels, bins)."""
    n = int(round(bin_s * sfreq))
    T = (X.shape[-1] // n) * n
    return X[..., :T].reshape(*X.shape[:-1], T // n, n).mean(-1)
