"""Cross-dataset audit of imagined-speech decoding: one protocol, the same checks for every dataset.

Input: derivatives/<dataset>/sub-*.npz with X (trials x channels x times), y, block and times; the
windows are given on the command line in seconds relative to the time axis of the file. Classifier:
shrinkage LDA on 100 ms bin means (--features evoked) or on log power in five
bands per channel (--features bandpower), with robust scaling, bad channels and rejection fitted on the
training trials only (folds.FoldPrep). Per participant:

  <window>             leave-one-block-out decoding of each window (imagined, and the stimulus,
                       overt and rest windows as positive controls / off-window check C1)
  segments, random     the imagined window cut into 1 s segments, segments split at random 80/20
                       (10 repetitions), as in many imagined-speech studies
  segments, block      the same segments, leave-one-block-out (no segment of a test trial in training)
  C2 stimulus->imag    decoder trained on the stimulus window of the training blocks, tested on the
                       imagined window of the held-out block (carryover of the cue response)
  C4 overt->imag       the same from the overt window (shared articulation)

p-values: 1,000 label permutations within blocks (KaraOne: blocks x sections) against the fixed
predictions; for segment analyses whole trials are permuted. Group level: fixed-effects permutation p
of the mean accuracy, and a one-sided Wilcoxon test of accuracy minus each participant's null mean.

    python code/audit.py derivatives/feis --name feis --win imagined=0,5 stimulus=-6,-1 overt=5,10 rest=10,15
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import folds
from stats import balanced_acc

N_PERM, BIN, SEG = 1000, 0.1, 1.0
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
FEATURES = "evoked"


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def crop(X, times, w):
    sel = (times >= w[0] - 1e-9) & (times < w[1] - 1e-9)
    return X[..., sel]


def binned(X, sf):
    """Features of the chosen kind: 100 ms bin means (evoked) or log band power (bandpower)."""
    if FEATURES == "bandpower":
        f, P = welch(X, sf, nperseg=min(int(sf), X.shape[-1]), axis=-1)
        return np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in BANDS], -1) + 1e-30).reshape(len(X), -1)
    n = int(round(BIN * sf))
    k = X.shape[-1] // n
    return X[..., :k * n].reshape(*X.shape[:2], k, n).mean(-1).reshape(len(X), -1)


def block_decode(Xtr_win, Xte_win, y, block, sf):
    """Leave-one-block-out; train on Xtr_win of the training blocks, test Xte_win of the held-out block."""
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        te = block == b
        prep = folds.FoldPrep().fit(Xtr_win[~te])
        A, ka = prep.transform(Xtr_win)
        B, kb = prep.transform(Xte_win)
        tr, tst = ~te & ka, te & kb
        if tst.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        pred[tst] = lda().fit(binned(A[tr], sf), y[tr]).predict(binned(B[tst], sf))
    return pred


def segments(X, times, w, sf):
    n = int(round(SEG * sf))
    W = crop(X, times, w)
    k = W.shape[-1] // n
    return np.stack([W[..., i * n:(i + 1) * n] for i in range(k)], 1)  # trials x segments x ch x t


def perm_null(y, group, pred, seed, unit=None):
    """Labels permuted within groups (blocks, or blocks x sections) against the fixed predictions.
    With unit (trial index of each segment), whole trials are permuted, so that all segments of one
    trial keep a common label, as in the data."""
    rng = np.random.RandomState(seed)
    ok = pred >= 0
    unit = np.arange(len(y)) if unit is None else unit
    first = np.unique(unit, return_index=True)[1]
    uy, ug = y[first], group[first]
    UY = np.tile(uy, (N_PERM, 1))
    for g in np.unique(ug):
        idx = np.flatnonzero(ug == g)
        UY[:, idx] = uy[idx][rng.rand(N_PERM, len(idx)).argsort(1)]
    pos = np.searchsorted(np.unique(unit), unit)
    Y = UY[:, pos]
    k = len(np.unique(y))
    return balanced_acc(y[ok][None], pred[ok], k)[0], balanced_acc(Y[:, ok], pred[ok], k)


def participant(path, wins, seed):
    d = folds.load(path)
    y, block, times = d["y"] - d["y"].min(), d["block"], d["times"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"]
    rows = []
    # permutation groups: blocks, and for KaraOne blocks x section (phoneme prompts first, words second)
    section = (np.array([not str(n).startswith("/") for n in d["labels"][y]], int)
               if "labels" in d and any(str(n).startswith("/") for n in d["labels"]) else np.zeros(len(y), int))
    pgroup = block * 10 + section

    def add(name, pred, yy=y, bb=pgroup, unit=None):
        acc, null = perm_null(yy, bb, pred, seed, unit)
        rows.append(dict(participant=path.stem, analysis=name, acc=acc, null_mean=null.mean(), null=null,
                         p=(1 + np.sum(null >= acc)) / (1 + N_PERM), n=int((pred >= 0).sum())))

    for name, w in wins.items():
        Xw = crop(X, times, w)
        add(name, block_decode(Xw, Xw, y, block, sf))
    Xi = crop(X, times, wins["imagined"])
    if "stimulus" in wins:
        Xs = crop(X, times, wins["stimulus"])[..., :Xi.shape[-1]]
        Xi_s = Xi[..., :Xs.shape[-1]]
        add("C2 stimulus->imagined", block_decode(Xs, Xi_s, y, block, sf))
    if "overt" in wins:
        Xo = crop(X, times, wins["overt"])[..., :Xi.shape[-1]]
        Xi_o = Xi[..., :Xo.shape[-1]]
        add("C4 overt->imagined", block_decode(Xo, Xi_o, y, block, sf))
    # segment-level splits of the imagined window
    S = segments(X, times, wins["imagined"], sf)
    n_tr, n_seg = S.shape[:2]
    Sf = S.reshape(n_tr * n_seg, *S.shape[2:])
    ys, bs, trial = np.repeat(y, n_seg), np.repeat(block, n_seg), np.repeat(np.arange(n_tr), n_seg)
    gs = np.repeat(pgroup, n_seg)
    add("segments, block", block_decode(Sf, Sf, ys, bs, sf), ys, gs, trial)
    rng = np.random.RandomState(seed)
    accs, nulls = [], []
    for r in range(10):
        test = rng.rand(len(ys)) < 0.2
        prep = folds.FoldPrep().fit(Sf[~test])
        A, k = prep.transform(Sf)
        pred = np.full(len(ys), -1)
        tr, te = ~test & k, test & k
        pred[te] = lda().fit(binned(A[tr], sf), ys[tr]).predict(binned(A[te], sf))
        a, nl = perm_null(ys, np.repeat(section, n_seg), pred, seed + r, trial)
        accs.append(a); nulls.append(nl)
    acc, null = np.mean(accs), np.mean(nulls, 0)
    rows.append(dict(participant=path.stem, analysis="segments, random", acc=acc, null_mean=null.mean(), null=null,
                     p=(1 + np.sum(null >= acc)) / (1 + N_PERM), n=int(len(ys))))
    print(path.stem, {r["analysis"]: round(100 * r["acc"], 1) for r in rows}, flush=True)
    return rows, len(np.unique(y))


CKPT = Path("results/checkpoints")


def checkpoint(tag, fn):
    """Result of fn(), stored per participant under results/checkpoints, so that an interrupted run
    resumes with the participants not yet finished."""
    f = CKPT / f"{tag}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    out = fn()
    CKPT.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, f.with_suffix(".tmp"))
    os.replace(f.with_suffix(".tmp"), f)
    return out


def run_one(path, wins, seed, features, name):
    global FEATURES
    FEATURES = features  # worker processes do not inherit the global set in main
    w = "_".join(f"{k}{v[0]:g},{v[1]:g}" for k, v in sorted(wins.items()))
    return checkpoint(f"audit_{name}_{features}_{path.stem}_{w}_s{seed}", lambda: participant(path, wins, seed))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--win", nargs="+", required=True, help="name=start,end in s; 'imagined' is required")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--features", default="evoked", choices=["evoked", "bandpower"])
    a = ap.parse_args()
    global FEATURES
    FEATURES = a.features
    wins = {k: tuple(float(v) for v in s.split(",")) for k, s in (w.split("=") for w in a.win)}
    files = sorted(a.data.glob("sub-*.npz"))
    out = Parallel(n_jobs=a.jobs)(delayed(run_one)(f, wins, i, a.features, a.name) for i, f in enumerate(files))
    rows = [r for rs, _ in out for r in rs]
    chance = 1.0 / out[0][1]
    df = pd.DataFrame(rows)
    a.name = f"{a.name}_{a.features}"
    df.drop(columns="null").assign(dataset=a.name).to_csv(f"results/audit_{a.name}_participants.csv", index=False)
    group = []
    for name, g in df.groupby("analysis", sort=False):
        acc = g.acc.to_numpy()
        gnull = np.mean(np.stack(g.null.to_numpy()), 0)
        group.append(dict(dataset=a.name, analysis=name, chance=100 * chance, mean=100 * acc.mean(),
                          min=100 * acc.min(), max=100 * acc.max(), n_sig=int((g.p < 0.05).sum()), n=len(g),
                          p_perm=(1 + np.sum(gnull >= acc.mean())) / (1 + N_PERM),
                          p_wilcoxon=wilcoxon(acc - g.null_mean.to_numpy(), alternative="greater").pvalue))
    gdf = pd.DataFrame(group)
    gdf.to_csv(f"results/audit_{a.name}.csv", index=False)
    print(gdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
