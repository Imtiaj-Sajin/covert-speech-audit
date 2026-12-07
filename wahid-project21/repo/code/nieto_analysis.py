"""Generalisation (O5): the same evaluation protocol on the inner-speech EEG dataset of
Nieto et al. (2022), OpenNeuro ds003626 (preprocessed epochs, 128 EEG + 8 EXG channels, 256 Hz).

Four words (chance 25%), three conditions (pronounced, inner, visualised), three sessions.
Split: leave-one-session-out within participant. Classifier: shrinkage LDA on 200 ms bins, with
fold-wise preprocessing fitted on training sessions only. Chance from 200 label permutations
within sessions. Windows (time 0 = cue onset): cue 0-0.5 s, action 1.0-3.5 s, pre-cue -0.5-0 s.

Rows written per participant:
  inner / pronounced / visualised       action-window decoding of each condition
  C1 inner, pre-cue                      off-window check
  C2 inner, cue -> action early / late    transfer from the visual cue response (0.5 s windows)
  C4 inner, EXG only; pronounced, EXG    decoding from the EOG/EMG channels alone
  C4 pronounced -> inner                 transfer from overt to inner speech

    python code/nieto_analysis.py G:/ci_data/nieto_ds003626/derivatives results/nieto.csv
    python code/nieto_analysis.py G:/ci_data/nieto_ds003626/derivatives results/nieto_exg.csv --exg-split

--exg-split: eye and mouth channels separately (Nieto et al., 2022: EXG1-2 ear lobes, reference;
EXG3-4 temples, horizontal EOG; EXG5-6 above and below the right eye, vertical EOG; EXG7-8
superior and inferior right orbicularis oris, EMG).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

mne.set_log_level("ERROR")
COND = {0: "pronounced", 1: "inner", 2: "visualised"}
WIN = {"action": (1.0, 3.5), "cue": (0.0, 0.5), "precue": (-0.5, 0.0),
       "action_early": (1.0, 1.5), "action_late": (3.0, 3.5)}  # equal length to the cue window
N_PERM = 200
N_JOBS = 24


def load(sub_dir):
    X, E, ev = [], [], []
    for ses in sorted(sub_dir.glob("ses-*")):
        stem = f"{sub_dir.name}_{ses.name}"
        eeg = mne.read_epochs(ses / f"{stem}_eeg-epo.fif")
        exg = mne.read_epochs(ses / f"{stem}_exg-epo.fif")
        X.append(eeg.get_data().astype(np.float32))
        E.append(exg.get_data().astype(np.float32))
        ev.append(np.load(ses / f"{stem}_events.dat", allow_pickle=True))
        times = eeg.times
    return np.concatenate(X), np.concatenate(E), np.concatenate(ev), times


def cut(X, times, win):
    t0, t1 = WIN[win]
    return X[..., (times >= t0) & (times < t1)]


BIN_S = 0.2  # 200 ms bins keep the EEG feature count manageable (128 channels)


def feats(X, sf):
    n = int(round(BIN_S * sf))
    T = (X.shape[-1] // n) * n
    return X[..., :T].reshape(*X.shape[:-1], T // n, n).mean(-1).reshape(len(X), -1)


def fold_features(train_X, test_X, ses_tr, ses_te, sf):
    """Label-independent part of each leave-one-session-out fold, computed once."""
    out = []
    for s in np.unique(ses_te):
        tr, te = ses_tr != s, ses_te == s
        prep = folds.FoldPrep().fit(train_X[tr])
        Xtr, ktr = prep.transform(train_X[tr])
        Xte, kte = prep.transform(test_X[te])
        out.append((tr, te, ktr, kte, feats(Xtr[ktr], sf), feats(Xte[kte], sf)))
    return out


def fold_predict(fl, y_tr, y_te, ses_tr, seed=None):
    pred = np.full(len(y_te), -1)
    rng = None if seed is None else np.random.RandomState(seed)
    for tr, te, ktr, kte, Ftr, Fte in fl:
        y = y_tr[tr]
        if rng is not None:  # permute labels within training sessions
            y = y.copy()
            for g in np.unique(ses_tr[tr]):
                i = np.flatnonzero(ses_tr[tr] == g)
                y[i] = rng.permutation(y[i])
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ftr, y[ktr])
        p = np.full(te.sum(), -1)
        p[kte] = clf.predict(Fte)
        pred[te] = p
    ok = pred >= 0
    return balanced_accuracy_score(y_te[ok], pred[ok])


def test(name, args, sf):
    train_X, test_X, y_tr, y_te, ses_tr, ses_te = args
    fl = fold_features(train_X, test_X, ses_tr, ses_te, sf)
    acc = fold_predict(fl, y_tr, y_te, ses_tr)
    null = Parallel(n_jobs=N_JOBS)(delayed(fold_predict)(fl, y_tr, y_te, ses_tr, i) for i in range(N_PERM))
    return dict(analysis=name, balanced_acc=acc, p=(1 + np.sum(np.array(null) >= acc)) / (1 + N_PERM))


EXG_SETS = {"EOG only": slice(2, 6), "EMG only": slice(6, 8)}


def run(sub_dir, exg_split=False):
    X, E, ev, times = load(sub_dir)
    sf = 1 / (times[1] - times[0])
    y, cond, ses = ev[:, 1], ev[:, 2], ev[:, 3]
    m = {c: cond == k for k, c in COND.items()}
    jobs = []
    if exg_split:
        for c in COND.values():
            for name, sl in EXG_SETS.items():
                G = cut(E[m[c]][:, sl], times, "action")
                jobs.append((f"{c}, {name}", (G, G, y[m[c]], y[m[c]], ses[m[c]], ses[m[c]])))
        rows = [test(n, a, sf) for n, a in jobs]
        for r in rows:
            r["participant"] = sub_dir.name
        print(sub_dir.name, [(r["analysis"], round(r["balanced_acc"], 3)) for r in rows], flush=True)
        return rows
    for c in COND.values():
        A = cut(X[m[c]], times, "action")
        jobs.append((c, (A, A, y[m[c]], y[m[c]], ses[m[c]], ses[m[c]])))
    I = m["inner"]
    P = cut(X[I], times, "precue")
    jobs.append(("C1 inner, pre-cue", (P, P, y[I], y[I], ses[I], ses[I])))
    for part in ("action_early", "action_late"):  # transfer needs windows of equal length
        jobs.append((f"C2 inner, cue -> {part}", (cut(X[I], times, "cue"), cut(X[I], times, part),
                                                  y[I], y[I], ses[I], ses[I])))
    for c in ("inner", "pronounced"):
        G = cut(E[m[c]], times, "action")
        jobs.append((f"C4 {c}, EXG only", (G, G, y[m[c]], y[m[c]], ses[m[c]], ses[m[c]])))
    Pr = m["pronounced"]
    jobs.append(("C4 pronounced -> inner", (cut(X[Pr], times, "action"), cut(X[I], times, "action"),
                                            y[Pr], y[I], ses[Pr], ses[I])))
    rows = [test(n, a, sf) for n, a in jobs]
    for r in rows:
        r["participant"] = sub_dir.name
    print(sub_dir.name, [(r["analysis"], round(r["balanced_acc"], 3)) for r in rows], flush=True)
    return rows


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    subs = sorted(p for p in root.glob("sub-*") if len(list(p.glob("ses-*/*_events.dat"))) == 3)
    rows = [run(s, "--exg-split" in sys.argv) for s in subs]  # permutations are parallelised inside
    df = pd.DataFrame([r for rs in rows for r in rs])
    df.to_csv(out, index=False)
    print(df.groupby("analysis").agg(mean=("balanced_acc", "mean"),
                                     sig=("p", lambda p: int((p < 0.05).sum())),
                                     n=("p", "size")).round(3).to_string())


if __name__ == "__main__":
    main()
