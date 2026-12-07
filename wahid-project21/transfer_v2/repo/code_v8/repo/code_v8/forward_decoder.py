"""Forward-model decoder: a generative model of how a word produces the recording, decoded by
asking which word's model explains a trial best, with diagnostics that say which layer loses accuracy.

Generative model for trial i of word w (after preprocessing):

    x_i(t) = W^{-1/2} P m_w(t - tau_i) + drift_i(t) + noise_i(t),   noise ~ N(0, Sigma_rest)

  layer 1  preprocessing   linear detrend per trial (removes drift_i), band limit, decimate
  layer 2  noise model     Sigma estimated from the participant's REST recordings, not from task
                           trials, so it is word-free; the data are whitened with Sigma^{-1/2}
  layer 3  signal space    P = top-k spatial components of the whitened class-mean time courses
  layer 4  timing          tau_i is an unknown per-trial delay with a Gaussian prior; templates are
                           learned by EM (supervised multi-reference alignment) and decoding
                           marginalises over tau
  layer 5  templates       m_w are James-Stein shrunk towards the grand mean by their own measured
                           signal-to-noise, so weak words fall back to the common response
  layer 6  cross-window    optional prior: the silent-window template is shrunk towards the same
                           word's template from a source window (picture) where information exists

Decision: p(w | x) is proportional to sum_tau p(tau) exp(<x_tau, m_w> - |m_w|^2 / 2)  (unit whitened noise).

Diagnostics per participant and window: accuracy, accuracy with each layer switched off (ablation),
split-half template reliability (is there a stable word signal at all), template SNR, and the
whiteness of test residuals (is the noise model right).

Usage:
    python -W ignore code/forward_decoder.py EPOCHS OUT.csv --windows picture=0:2 silent=4:6
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend, resample_poly
from scipy.special import logsumexp
from sklearn.covariance import ledoit_wolf

FS_OUT = 50          # Hz after decimation
PAD = float(os.environ.get("FD_PAD", 0.3))  # s of extra data either side of the window, room for the delay search
K = 16               # spatial components
TAU_SD = 0.15        # s, prior sd of the per-trial delay
EM_ITERS = 6


BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 48), "hgamma": (60, 95)}
REP = os.environ.get("FD_REP", "wave")  # wave: evoked waveform; env: log band-power envelopes; both: stacked


def envelopes(X, times, t0, t1, pad):
    """Log power envelope in each band, computed on a margin-extended cut, then cut to the window."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    fs = 1.0 / np.median(np.diff(times))
    mg = 0.5
    m = (times >= t0 - pad - mg - 1e-9) & (times < t1 + pad + mg - 1e-9)
    Y = X[..., m].astype(np.float64)
    # the filter margin may run past the epoch end (e.g. overt 6-8 s in an 8 s epoch): reflect-pad
    want = int(round((t1 - t0 + 2 * pad + 2 * mg) * fs))
    lo = max(0, int(round((times[0] - (t0 - pad - mg)) * fs)))
    hi = max(0, want - Y.shape[-1] - lo)
    if lo or hi:
        Y = np.pad(Y, [(0, 0), (0, 0), (lo, hi)], mode="reflect")
    inner = slice(int(round(mg * fs)), Y.shape[-1] - int(round(mg * fs)))
    out = []
    for lo, hi in BANDS.values():
        if hi >= fs / 2:
            continue
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        pw = np.abs(hilbert(sosfiltfilt(sos, Y, axis=-1), axis=-1)) ** 2
        e = np.log(pw + 1e-6 * np.median(pw))[..., inner]          # floor relative to the data scale
        out.append(e)
    E = detrend(np.concatenate(out, axis=1), axis=-1, type="constant")
    q = int(round(fs / FS_OUT))
    return resample_poly(E, 1, q, axis=-1) if q > 1 else E


def prep(X, times, t0, t1, pad):
    if REP == "env":
        return envelopes(X, times, t0, t1, pad)
    if REP == "both":
        a, b = wave(X, times, t0, t1, pad), envelopes(X, times, t0, t1, pad)
        return np.concatenate([a / a.std(), b / b.std()], axis=1)
    return wave(X, times, t0, t1, pad)


def wave(X, times, t0, t1, pad):
    """Cut [t0-pad, t1+pad], detrend each channel per trial, decimate to FS_OUT."""
    fs = 1.0 / np.median(np.diff(times))
    m = (times >= t0 - pad - 1e-9) & (times < t1 + pad - 1e-9)
    Y = detrend(X[..., m].astype(np.float64), axis=-1, type="linear")
    q = int(round(fs / FS_OUT))
    return resample_poly(Y, 1, q, axis=-1) if q > 1 else Y


def whitener(R):
    """Sigma^{-1/2} from rest epochs (n, ch, t), Ledoit-Wolf shrunk."""
    S, _ = ledoit_wolf(R.transpose(0, 2, 1).reshape(-1, R.shape[1]))
    e, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.maximum(e, e.max() * 1e-4))) @ V.T


def segments(Z, T):
    """All length-T segments: (n, k, Ttot) -> (n, S, k, T)."""
    S = Z.shape[-1] - T + 1
    return np.stack([Z[..., s:s + T] for s in range(S)], axis=1)


class ForwardDecoder:
    def __init__(self, T, S, k=K, use_white=True, use_shift=True, use_shrink=True, prior=None, lam=0.0):
        self.T, self.S, self.k = T, S, k
        self.use_white, self.use_shift, self.use_shrink = use_white, use_shift, use_shrink
        self.prior, self.lam = prior, lam
        sd = TAU_SD * FS_OUT
        s = np.arange(S) - (S - 1) / 2
        lp = -0.5 * (s / sd) ** 2 if use_shift else np.where(s == 0, 0.0, -np.inf)
        self.logp_tau = lp - logsumexp(lp)

    def _space(self, X, W):
        Z = np.einsum("ij,njt->nit", W, X)
        return Z

    def fit(self, X, y, R):
        self.W = whitener(R) if self.use_white else np.diag(1 / X.std(axis=(0, 2)))
        Z = self._space(X, self.W)
        c = (Z.shape[-1] - self.T) // 2
        self.classes = np.unique(y)
        mu = np.stack([Z[y == w][..., c:c + self.T].mean(0) for w in self.classes])  # (C, ch, T)
        mu = mu - mu.mean(0)
        U, _, _ = np.linalg.svd(mu.transpose(1, 0, 2).reshape(mu.shape[1], -1), full_matrices=False)
        self.P = U[:, :self.k].T                                  # (k, ch) orthonormal rows
        # task-noise model: per-component residual variance around the class means
        Zc = np.einsum("kc,nct->nkt", self.P, Z)[..., c:c + self.T]
        res = np.concatenate([Zc[y == w] - Zc[y == w].mean(0) for w in self.classes])
        sd_ = res.std(axis=(0, 2))
        self.P = self.P / np.maximum(sd_, np.median(sd_) * 0.1)[:, None]         # unit task noise per component
        seg = segments(np.einsum("kc,nct->nkt", self.P, Z), self.T)   # (n, S, k, T)
        M = {}
        for w in self.classes:
            sg = seg[y == w]
            m = sg[:, (self.S - 1) // 2].mean(0)
            for _ in range(EM_ITERS if self.use_shift else 0):
                ll = np.einsum("nskt,kt->ns", sg, m) + self.logp_tau
                post = np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
                m = np.einsum("ns,nskt->kt", post, sg) / len(sg)
            M[w] = m
        self.n = {w: int((y == w).sum()) for w in self.classes}
        m0 = np.mean([M[w] for w in self.classes], 0)
        self.snr = {}
        for w in self.classes:
            d = M[w] - m0
            if self.prior is not None and self.lam > 0:
                d = (1 - self.lam) * d + self.lam * self.prior[w]
            ratio = self.n[w] * (d ** 2).mean(axis=1)            # per component; >1 = above noise
            self.snr[w] = float(ratio.max())
            c_js = np.maximum(0.0, 1 - 1 / ratio)[:, None] if self.use_shrink else 1.0
            M[w] = m0 + c_js * d
        self.M, self.m0 = M, m0
        self.seg_train, self.y_train = seg, y
        return self

    def deviations(self):
        return {w: self.M[w] - self.m0 for w in self.classes}

    def loglik(self, X):
        seg = segments(np.einsum("kc,nct->nkt", self.P, self._space(X, self.W)), self.T)
        L = np.stack([logsumexp(np.einsum("nskt,kt->ns", seg, self.M[w])
                                - 0.5 * (self.M[w] ** 2).sum() + self.logp_tau, axis=1)
                      for w in self.classes], axis=1)
        return L, seg

    def residual_whiteness(self, X, y):
        """Mean |off-diagonal| correlation and eigenvalue spread of test residuals in signal space."""
        L, seg = self.loglik(X)
        c = (self.S - 1) // 2
        r = np.stack([seg[i, c] - self.M[w] for i, w in enumerate(y)])  # (n, k, T)
        C = np.cov(r.transpose(1, 0, 2).reshape(self.k, -1))
        sd = np.sqrt(np.diag(C))
        Cr = C / np.outer(sd, sd)
        return float(np.abs(Cr[~np.eye(self.k, dtype=bool)]).mean()), float(np.diag(C).mean())


def split_block_reliability(Z, y, block, T):
    """Like split_half_reliability but the halves are odd versus even recording blocks, so slow
    drift that differs between blocks cannot make the word templates agree."""
    c = (Z.shape[-1] - T) // 2
    seg = Z[..., c:c + T]
    ub = np.unique(block)
    h1 = np.isin(block, ub[::2])
    A, B = [], []
    for w in np.unique(y):
        a, b = seg[(y == w) & h1], seg[(y == w) & ~h1]
        if len(a) == 0 or len(b) == 0:
            return np.nan
        A.append(a.mean(0)); B.append(b.mean(0))
    A, B = np.array(A), np.array(B)
    A -= A.mean(0); B -= B.mean(0)
    return float(np.corrcoef(A.ravel(), B.ravel())[0, 1])


def split_half_reliability(Z, y, T, rng):
    """Correlation between word-specific templates from two random halves of the trials, centre
    segment only. Near 0 means there is no stable word signal for any model to find."""
    c = (Z.shape[-1] - T) // 2
    seg = Z[..., c:c + T]
    rs = []
    for _ in range(20):
        A, B = [], []
        for w in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == w))
            h = len(idx) // 2
            A.append(seg[idx[:h]].mean(0)); B.append(seg[idx[h:2 * h]].mean(0))
        A, B = np.array(A), np.array(B)
        A -= A.mean(0); B -= B.mean(0)
        rs.append(np.corrcoef(A.ravel(), B.ravel())[0, 1])
    return float(np.mean(rs))


CONFIGS = {
    "full":        dict(),
    "no_white":    dict(use_white=False),
    "no_shift":    dict(use_shift=False),
    "no_shrink":   dict(use_shrink=False),
}


def run_participant(path, windows, prior_from=None, lams=(0.0,)):
    d = np.load(path, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    rest = d["rest"] if "rest" in d.files else None
    rng = np.random.default_rng(0)
    rows = []
    T = None
    blocks = np.unique(block)
    data = {w: prep(X, times, t0, t1, PAD) for w, (t0, t1) in windows.items()}
    if rest is not None:
        rt = np.arange(rest.shape[-1]) / 200.0
        mg = 0.5 if REP != "wave" else 0.0
        R = prep(rest, rt, rt[0] + mg, rt[-1] + 1e-6 - mg, 0.0)
    for wname, Xw in data.items():
        t0, t1 = windows[wname]
        T = int(round((t1 - t0) * FS_OUT))
        S = Xw.shape[-1] - T + 1
        # reliability diagnostic in whitened space (whitener from all rest; label-free)
        Wr = whitener(R) if rest is not None else np.eye(Xw.shape[1])
        Zr = np.einsum("ij,njt->nit", Wr, Xw)
        rel = split_half_reliability(Zr, y, T, rng)
        relb = split_block_reliability(Zr, y, block, T)
        cfgs = dict(CONFIGS)
        if prior_from and wname != prior_from:
            for lam in lams:
                if lam > 0:
                    cfgs[f"prior_{prior_from}_{lam}"] = dict(_prior=prior_from, lam=lam)
        for cname, cfg in cfgs.items():
            cfg = dict(cfg)
            src = cfg.pop("_prior", None)
            correct, nll, n_tot, snrs, offd = 0, 0.0, 0, [], []
            conf = np.zeros((len(np.unique(y)),) * 2, int)
            for b in blocks:
                tr, te = block != b, block == b
                Rtr = R if rest is not None else Xw[tr]
                prior = None
                if src:
                    sd = ForwardDecoder(T, data[src].shape[-1] - T + 1).fit(data[src][tr], y[tr], Rtr)
                    dm = ForwardDecoder(T, S, **cfg).fit(Xw[tr], y[tr], Rtr)
                    # express source deviations in the target model's spatial basis
                    prior = {}
                    for w in sd.classes:
                        # both models whiten with the same rest covariance, so whitened channel
                        # space is shared: source basis -> channels -> target basis
                        prior[w] = dm.P @ (sd.P.T @ sd.deviations()[w])
                        if prior[w].shape[-1] != T:
                            prior[w] = resample_poly(prior[w], T, prior[w].shape[-1], axis=-1)
                    dec = ForwardDecoder(T, S, prior=prior, **cfg).fit(Xw[tr], y[tr], Rtr)
                else:
                    dec = ForwardDecoder(T, S, **cfg).fit(Xw[tr], y[tr], Rtr)
                L, _ = dec.loglik(Xw[te])
                pred = dec.classes[L.argmax(1)]
                correct += (pred == y[te]).sum(); n_tot += te.sum()
                lp = L - logsumexp(L, axis=1, keepdims=True)
                ci = np.searchsorted(dec.classes, y[te])
                nll += -lp[np.arange(te.sum()), ci].sum()
                for a, p_ in zip(ci, L.argmax(1)):
                    conf[a, p_] += 1
                snrs.append(np.mean(list(dec.snr.values())))
                if cname == "full":
                    offd.append(dec.residual_whiteness(Xw[te], y[te])[0])
            rows.append(dict(participant=Path(path).stem, window=wname, config=cname,
                             acc=correct / n_tot, chance=1 / len(np.unique(y)), n=n_tot,
                             nll=nll / n_tot, snr=float(np.mean(snrs)), reliability=rel, rel_blocks=relb,
                             resid_offdiag=float(np.mean(offd)) if offd else np.nan,
                             confusion=";".join(map(str, conf.ravel()))))
            print(Path(path).stem, wname, cname, f"acc={correct / n_tot:.3f}", f"snr={np.mean(snrs):.2f}",
                  f"rel={rel:.3f}", f"relb={relb:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--prior-from", default=None)
    ap.add_argument("--lams", nargs="*", type=float, default=[0.0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rep", default="wave", choices=["wave", "env", "both"])
    ap.add_argument("--pad", type=float, default=0.3)
    a = ap.parse_args()
    global REP, PAD
    REP, PAD = a.rep, a.pad
    os.environ["FD_REP"], os.environ["FD_PAD"] = a.rep, str(a.pad)   # for joblib workers
    win = {w.split("=")[0]: tuple(float(v) for v in w.split("=")[1].split(":")) for w in a.windows}
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.jobs)(delayed(run_participant)(f, win, a.prior_from, a.lams) for f in files)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(a.out, index=False)
    from scipy.stats import ttest_1samp
    s = []
    for (w, c), g in df.groupby(["window", "config"], sort=False):
        t = ttest_1samp(g.acc - g.chance, 0, alternative="greater")
        s.append(dict(window=w, config=c, acc=g.acc.mean(), chance=g.chance.mean(),
                      above=int((g.acc > g.chance).sum()), n=len(g), p=t.pvalue,
                      snr=g.snr.mean(), reliability=g.reliability.mean(), rel_blocks=g.rel_blocks.mean(), resid_offdiag=g.resid_offdiag.mean()))
    s = pd.DataFrame(s)
    s.to_csv(str(a.out).replace(".csv", "_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
