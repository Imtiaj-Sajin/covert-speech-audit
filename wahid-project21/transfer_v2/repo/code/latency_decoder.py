"""Latency-tolerant decoding: is there a code whose onset varies from trial to trial?

The fixed-window decoders assume that a code appears at the same time on every trial. Here shrinkage
LDA is trained on sliding windows (1 s of 100 ms bins, 100 ms steps), every window of a training trial
counting as an example of its object, and the log-posteriors of a held-out trial are summed over
latencies. Preprocessing and leave-one-block-out splits are those of the other decoders.

The variant (window 0.5, 1 or 1.5 s; max or sum over latencies; with or without iteratively keeping
each training trial's best window) was chosen on planted codes only, before silent naming was decoded;
it is validated on real steps and on planted codes with latency jitter (+-200 and +-500 ms).

    python code/latency_decoder.py derivatives/epochs --out results/latency.csv
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds
import sensitivity as S

WIN_BINS = 10  # 1 s of 100 ms bins
N_ITER = 0  # iterative selection of the best window (3) did worse on planted codes
N_PERM = 1000
ALPHAS = (0.0, 0.2, 0.3, 0.5, 1.0)
SINGLE_ALPHAS = (0.0, 0.3, 0.5, 1.0)
JITTER_MS = (0.0, 200.0, 500.0)


def lag_windows(F, win=WIN_BINS):
    """(trials, channels, bins) to (trials, lags, features)."""
    lags = F.shape[-1] - win + 1
    return np.stack([F[..., k:k + win].reshape(len(F), -1) for k in range(lags)], axis=1)


def latency_fold(Ftr, ytr, Fte, win=WIN_BINS, n_iter=N_ITER, agg="sum"):
    Wtr, Wte = lag_windows(Ftr, win), lag_windows(Fte, win)
    n, lags, dim = Wtr.shape
    classes = np.unique(ytr)
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    clf.fit(Wtr.reshape(-1, dim), np.repeat(ytr, lags))
    for _ in range(n_iter):
        logp = clf.predict_log_proba(Wtr.reshape(-1, dim)).reshape(n, lags, -1)
        own = logp[np.arange(n), :, np.searchsorted(classes, ytr)]
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(Wtr[np.arange(n), own.argmax(1)], ytr)
    logp = clf.predict_log_proba(Wte.reshape(-1, dim)).reshape(len(Wte), lags, -1)
    return classes[(logp.max(1) if agg == "max" else logsumexp(logp, axis=1)).argmax(1)]


def real_step(path, step, decoder, name):
    d = folds.load(path)
    y, block = d["y"], d["block"]
    steps = step.split("+")
    pred = np.full_like(y, -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        X = np.concatenate([folds.window(d["X"], d["times"], s) for s in steps], axis=-1)
        prep = folds.FoldPrep().fit(X[tr])
        Xtr, ktr = prep.transform(X[tr])
        Xte, kte = prep.transform(X[te])
        p = np.full(te.sum(), -1)
        p[kte] = decoder(folds.bin_time(Xtr[ktr], S.SFREQ), y[tr][ktr], folds.bin_time(Xte[kte], S.SFREQ))
        pred[te] = p
    ok = pred >= 0
    # group permutation test: the participant's null, labels permuted within blocks
    rng = np.random.RandomState(0)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        yp = y.copy()
        for b in np.unique(block):
            idx = np.flatnonzero(block == b)
            yp[idx] = y[rng.permutation(idx)]
        null[i] = balanced_accuracy_score(yp[ok], pred[ok])
    return dict(participant=path.stem, analysis=step, decoder=name, alpha=np.nan, lat_ms=np.nan, single_trial=False,
                balanced_acc=balanced_accuracy_score(y[ok], pred[ok]), n_kept=int(ok.sum())), null


def planted(path, alpha, lat_ms, single, decoder, name):
    r = S.run(path, alpha, 0.5 if lat_ms else 0.0, lat_ms, 0, single, decoder)
    return dict(participant=path.stem, analysis="planted", decoder=name, alpha=alpha, lat_ms=lat_ms, single_trial=single,
                balanced_acc=r["balanced_acc"], n_kept=r["n_kept"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/latency.csv"))
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    paths = sorted(a.epochs.glob("sub-*.npz"))
    dec = {"latency-tolerant": latency_fold, "fixed LDA": S.lda_fold}
    steps = ("picture", "overt", "action", "silent", "action+silent")
    real = Parallel(n_jobs=a.jobs)(delayed(real_step)(p, s, dec["latency-tolerant"], "latency-tolerant") for p in paths for s in steps)
    rows = [r for r, _ in real]
    jobs = [(p, al, lat, False, f, n) for p in paths for n, f in dec.items() for al in ALPHAS for lat in JITTER_MS]
    jobs += [(p, al, lat, True, f, n) for p in paths for n, f in dec.items() for al in SINGLE_ALPHAS for lat in JITTER_MS]
    rows += Parallel(n_jobs=a.jobs)(delayed(planted)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    chance = 1 / 6
    for s in steps:
        idx = [i for i, p in enumerate(real) if p[0]["analysis"] == s]
        obs = np.mean([real[i][0]["balanced_acc"] for i in idx])
        null = np.mean([real[i][1] for i in idx], axis=0)
        print(f"{s:15s} {100 * obs:5.1f}%  group permutation p={(1 + (null >= obs).sum()) / (1 + N_PERM):.3f}", flush=True)
    pl = df[df.analysis == "planted"]
    for (st, lat, al), g in pl.groupby(["single_trial", "lat_ms", "alpha"]):
        msg = []
        for n, gg in g.groupby("decoder"):
            x = 100 * (gg.balanced_acc - chance)
            msg.append(f"{n} {100 * gg.balanced_acc.mean():5.1f} (p={wilcoxon(x, alternative='greater').pvalue:.3f})")
        print(f"single={st} lat={lat:<5} alpha={al:<4} " + " | ".join(msg), flush=True)


if __name__ == "__main__":
    main()
