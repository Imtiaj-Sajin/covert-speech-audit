"""Sensitivity of the audit protocol on each EEG dataset: planted imagined-speech codes.

For each participant, a class-specific code is added to the imagined window only, and the window is
decoded exactly as in code/audit.py (shrinkage LDA, leave-one-block-out). Three code types, each on a
class-specific random spatial pattern:
  evoked         a class-specific 2-8 Hz waveform (1 s, starting 0.2 s after onset) with +-100 ms
                 trial-wise latency jitter and 50% trial-wise amplitude variation; evoked features
  evoked_jitter  the same with +-1 s latency jitter, closer to the variable timing of imagined speech
  power          a 13-30 Hz burst of random phase on every trial; class identity in the spatial pattern;
                 band-power features
Amplitude alpha is relative to the background activity in the code's own band: the median single-trial
standard deviation of the window after band-passing to 2-8 Hz (evoked codes) or 13-30 Hz (power code).
Detection threshold: the smallest alpha at which the group test used for imagined speech (Wilcoxon of
accuracy minus each participant's null mean) gives p < 0.05, and accuracy exceeds the accuracy without a code in the
same participants (paired one-sided Wilcoxon, p < 0.05); the accuracy reached there is reported too.

    python code/sensitivity_audit.py derivatives/feis --name feis --win 0 5
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon

import audit
import folds

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
KINDS = {"evoked": ((2, 8), 0.1, "evoked"), "evoked_jitter": ((2, 8), 1.0, "evoked"),
         "power": ((13, 30), None, "bandpower")}


def plant(X, y, times, win, sf, kind, alpha, seed):
    band, jitter, _ = KINDS[kind]
    rng = np.random.RandomState(seed)
    sos = butter(4, band, btype="band", fs=sf, output="sos")
    sel = np.flatnonzero((times >= win[0] - 1e-9) & (times < win[1] - 1e-9))
    scale = np.median(sosfiltfilt(sos, X[..., sel].astype(np.float64), axis=-1).std(axis=(1, 2)))
    n, n_cls, n_ch = int(sf), len(np.unique(y)), X.shape[1]
    wave = [sosfiltfilt(sos, rng.randn(3 * n))[n:2 * n] for _ in range(n_cls)]
    wave = [w / w.std() for w in wave]
    pat = [p / np.linalg.norm(p) * np.sqrt(n_ch) for p in rng.randn(n_cls, n_ch)]
    Xp = X.astype(np.float32).copy()
    lo, hi = sel[0], sel[-1] + 1 - n
    for i, c in enumerate(y):
        if jitter is not None:
            j = int(jitter * sf)
            start = int(np.clip(sel[0] + int(0.2 * sf) + rng.randint(-j, j + 1), lo, hi))
            w = wave[c] * (1 + 0.5 * rng.randn())
        else:
            start = sel[0] + int(0.2 * sf)
            w = sosfiltfilt(sos, rng.randn(3 * n))[n:2 * n]
            w = w / w.std()
        Xp[i, :, start:start + n] += alpha * scale * np.outer(pat[c], w)
    return Xp


def one(path, win, kind, alpha, seed):
    d = folds.load(path)
    y, block, times = d["y"] - d["y"].min(), d["block"], d["times"]
    sf = 1.0 / np.median(np.diff(times))
    audit.FEATURES = KINDS[kind][2]
    X = plant(d["X"], y, times, win, sf, kind, alpha, seed) if alpha > 0 else d["X"]
    Xw = audit.crop(X, times, win)
    pred = audit.block_decode(Xw, Xw, y, block, sf)
    acc, null = audit.perm_null(y, block, pred, seed)
    return dict(participant=path.stem, kind=kind, alpha=alpha, acc=acc, null_mean=null.mean(),
                p=(1 + np.sum(null >= acc)) / (1 + audit.N_PERM), chance=1 / len(np.unique(y)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--win", type=float, nargs=2, required=True)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    files = sorted(a.data.glob("sub-*.npz"))
    jobs = [(f, tuple(a.win), k, al, i) for k in KINDS for al in ALPHAS for i, f in enumerate(files)]
    def run(f, win, kind, alpha, seed):
        tag = f"sens_{a.name}_{f.stem}_{kind}_a{alpha:g}_w{win[0]:g},{win[1]:g}_s{seed}"
        return audit.checkpoint(tag, lambda: one(f, win, kind, alpha, seed))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(*j) for j in jobs))
    df.to_csv(f"results/sensitivity_audit_{a.name}_participants.csv", index=False)
    out = []
    for k, gk in df.groupby("kind", sort=False):
        base = gk[gk.alpha == 0].set_index("participant").acc
        for al, g in gk.groupby("alpha"):
            acc = g.set_index("participant").acc.reindex(base.index)
            p = np.nan if al == 0 else wilcoxon(acc - base, alternative="greater").pvalue
            nm = g.set_index("participant").null_mean.reindex(base.index)
            # the group test used for imagined speech: accuracy minus each participant's null mean
            p_group = wilcoxon(acc - nm, alternative="greater").pvalue
            out.append(dict(dataset=a.name, kind=k, alpha=al, chance=100 * g.chance.iloc[0], mean=100 * acc.mean(),
                            gain=100 * (acc - base).mean(), n_sig=int((g.p < 0.05).sum()), n=len(g), p_vs_unplanted=p,
                            p_group=p_group))
    o = pd.DataFrame(out)
    o.to_csv(f"results/sensitivity_audit_{a.name}.csv", index=False)
    print(o.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
