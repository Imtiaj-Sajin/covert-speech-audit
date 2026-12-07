"""MegNIST: is digit information present outside the digit cue?

Each digit is shown for 0.75 s and followed by 0.75 s of rest (1.5 s per trial). Epochs are cut
from the preprocessed continuous recordings around each digit onset and three 0.4 s windows are
decoded with the classical pipeline (fold-wise preprocessing, 100 ms bins, shrinkage LDA),
leave-one-day-out, with 200 within-day label permutations:

  precue     -0.4-0.0 s   end of the previous trial's rest (C1: current digit should be at chance)
  cue         0.1-0.5 s   response to the digit on screen
  late_rest   1.1-1.5 s   rest, from 0.35 s after digit offset until the next digit

and a transfer test (C2): decoders trained on the cue window, tested on the late-rest window.

    python code/megnist_rest.py G:/ci_data/megnist --out results/ext_megnist_rest.csv
    python code/megnist_rest.py G:/ci_data/megnist --neighbours --out results/ext_megnist_neighbours.csv

--neighbours: the late-rest and pre-cue windows labelled with the next and the previous digit of the
same run, to test whether late-rest decoding reflects the next digit (anticipation, or its response
spreading back through filtering) or the previous one; also the digit repeat rate.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import decode_baselines as db
import folds

mne.set_log_level("ERROR")
SF = 200.0
WIN = {"precue": (-0.4, 0.0), "cue": (0.1, 0.5), "late_rest": (1.1, 1.5)}
N_PERM, N_JOBS = 200, int(os.environ.get("N_JOBS", 6))


def load(root):
    X = {k: [] for k in WIN}
    y, day, run = [], [], []
    for f in sorted(root.glob("derivatives/preproc/sub-0/ses-*/meg/*_meg.fif")):
        raw = mne.io.read_raw_fif(f, preload=True).pick("meg")
        ev = mne.read_epochs(str(f).replace("_meg.fif", "_epo.fif"), preload=False).events
        ep = mne.Epochs(raw, ev, tmin=-0.5, tmax=1.55, baseline=None, preload=True,
                        reject_by_annotation=False).resample(SF)
        t = ep.times
        data = ep.get_data().astype(np.float32)
        for k, (a, b) in WIN.items():
            sel = (t >= a - 1e-9) & (t < b - 1e-9)
            X[k].append(data[..., sel][..., :int(round((b - a) * SF))])
        y.append(ep.events[:, 2] - 10)
        day.append(np.full(len(ep), int(f.name.split("_ses-")[1].split("_")[0])))
        run.append(np.full(len(ep), len(run)))
        print(f.name, data.shape, flush=True)
    return {k: np.concatenate(v) for k, v in X.items()}, np.concatenate(y), np.concatenate(day), np.concatenate(run)


def neighbours(y, run):
    """Next and previous digit within the same run (-1 at run edges)."""
    nxt, prv = np.full(len(y), -1), np.full(len(y), -1)
    same_next = np.r_[run[1:] == run[:-1], False]
    nxt[same_next] = y[1:][same_next[:-1]]
    same_prev = np.r_[False, run[1:] == run[:-1]]
    prv[same_prev] = y[:-1][same_prev[1:]]
    return nxt, prv


def transfer_folds(X_tr_win, X_te_win, block):
    """Fold features for train-on-one-window, test-on-another (preprocessing fitted on training)."""
    out = []
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(X_tr_win[tr])
        Xtr, ktr = prep.transform(X_tr_win[tr])
        Xte, kte = prep.transform(X_te_win[te])
        out.append((tr, te, ktr, kte, folds.bin_time(Xtr[ktr], SF).reshape(ktr.sum(), -1),
                    folds.bin_time(Xte[kte], SF).reshape(kte.sum(), -1)))
    return out


def evaluate(name, fl, y, day):
    pred = db.lobo_predict(fl, y, day)
    ba, f1, ok = db.score(y, pred)
    seeds = np.random.RandomState(0).randint(0, 2**31 - 1, N_PERM)
    null = np.array(Parallel(n_jobs=N_JOBS)(delayed(db.null_score)(fl, y, day, s) for s in seeds))
    p = (1 + np.sum(null >= ba)) / (1 + N_PERM)
    print(f"{name:22s} BA={ba:.3f} chance95={np.percentile(null, 95):.3f} p={p:.3f} kept={ok.sum()}", flush=True)
    return dict(analysis=name, balanced_acc=ba, chance_mean=null.mean(), chance_95=np.percentile(null, 95), p=p,
                n_kept=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/ext_megnist_rest.csv"))
    ap.add_argument("--neighbours", action="store_true")
    a = ap.parse_args()
    db.SFREQ = SF  # 100 ms bins at the resampled rate
    X, y, day, run = load(a.root)
    rows = []
    if a.neighbours:
        nxt, prv = neighbours(y, run)
        ok = nxt >= 0
        print(f"repeat rate {np.mean(nxt[ok] == y[ok]):.3f} (chance 0.100)", flush=True)
        rows.append(dict(analysis="repeat rate", balanced_acc=np.mean(nxt[ok] == y[ok])))
        for lab, yy in (("next", nxt), ("previous", prv)):
            m = yy >= 0
            for k in ("late_rest", "precue"):
                rows.append(evaluate(f"{k}, {lab} digit", db.fold_features(X[k][m], day[m]), yy[m], day[m]))
                pd.DataFrame(rows).to_csv(a.out, index=False)
        return
    for k in WIN:
        rows.append(evaluate(k, db.fold_features(X[k], day), y, day))
        pd.DataFrame(rows).to_csv(a.out, index=False)
    rows.append(evaluate("cue -> late_rest", transfer_folds(X["cue"], X["late_rest"], day), y, day))
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
