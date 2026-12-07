"""Convert the external validation datasets to the epoch-cache format used by train_tcn.py.

nieto   inner-speech EEG (ds003626): inner-condition trials are the targets; pronounced-condition
        trials of the same participant are stored as X_overt for the articulation subspace.
        Windows (cue onset = 0): silent = inner speech 1.5-3.5 s, picture = cue -0.5-1.5 s,
        baseline -0.5-0 s. block = session. Resampled to 200 Hz.
megnist imagined digits (one participant, 4 days x 3 runs): epochs -0.05-0.95 s around the
        digit cue; silent = 0-0.95 s. block = day (leave-one-day-out). Resampled to 200 Hz.

    python code/prepare_external.py nieto G:/ci_data/nieto_ds003626/derivatives derivatives/nieto
    python code/prepare_external.py megnist G:/ci_data/megnist derivatives/megnist
"""
import sys
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")
SF = 200.0


def tau_bins(order, n=5):
    return np.minimum((order * n) // max(len(order), 1), n - 1)


def nieto(root, out):
    for sub in sorted(p for p in root.glob("sub-*") if len(list(p.glob("ses-*/*_events.dat"))) == 3):
        X, ev = [], []
        for ses in sorted(sub.glob("ses-*")):
            stem = f"{sub.name}_{ses.name}"
            ep = mne.read_epochs(ses / f"{stem}_eeg-epo.fif").resample(SF)
            X.append(ep.get_data().astype(np.float32))
            ev.append(np.load(ses / f"{stem}_events.dat", allow_pickle=True))
            times = ep.times
        X, ev = np.concatenate(X), np.concatenate(ev)
        y, cond, ses = ev[:, 1], ev[:, 2], ev[:, 3]
        inner, pron = cond == 1, cond == 0
        tau = np.zeros(len(y), int)
        for s in np.unique(ses):
            i = np.flatnonzero(inner & (ses == s))
            tau[i] = tau_bins(np.arange(len(i)))
        np.savez(out / f"{sub.name}.npz", X=X[inner], y=y[inner], block=ses[inner], tau=tau[inner],
                 times=times, X_overt=X[pron], block_overt=ses[pron],
                 win_names=np.array(["silent", "picture", "baseline"]),
                 win_bounds=np.array([[1.5, 3.5], [-0.5, 1.5], [-0.5, 0.0]]),
                 carry_windows=np.array(["picture"]))
        print(sub.name, X[inner].shape, "overt", X[pron].shape, flush=True)


def megnist(root, out):
    X, y, day, tau = [], [], [], []
    for f in sorted(root.glob("derivatives/preproc/sub-0/ses-*/meg/*_epo.fif")):
        ep = mne.read_epochs(f).pick("meg").resample(SF)
        lab = ep.events[:, 2] - 10  # digit codes 10-19 -> 0-9
        X.append(ep.get_data().astype(np.float32))
        y.append(lab)
        d = int(f.name.split("_ses-")[1].split("_")[0])
        day.append(np.full(len(lab), d))
        tau.append(tau_bins(np.arange(len(lab))))
        times = ep.times
        print(f.name, ep.get_data().shape, flush=True)
    np.savez(out / "sub-megnist.npz", X=np.concatenate(X), y=np.concatenate(y),
             block=np.concatenate(day), tau=np.concatenate(tau), times=times,
             win_names=np.array(["silent"]), win_bounds=np.array([[0.0, 0.95]]))


if __name__ == "__main__":
    kind, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    {"nieto": nieto, "megnist": megnist}[kind](root, out)
