"""Nieto et al. 2022 "Thinking out loud" (OpenNeuro ds003626, derivatives) -> repo epochs format.

One .npz per participant and condition (pronounced / inner / visualized): X (n, 128, T) at 200 Hz,
y (word 0-3: up, down, right, left), block (= session 1-3; folds are leave-one-session-out),
times (-0.5 .. 4 s from cue onset), rest (the 15 s baseline of each session, cut into 2 s pieces).
events.dat are pickled arrays; they are read with code/safe_npload.py (numpy arrays only).
File names may carry a temporary suffix (the E: drive refused the download's final rename).

    python -I -W ignore code/convert_nieto.py E:/ci_data/nieto_raw/derivatives E:/ci_data/nieto_deriv
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mne
import numpy as np

import safe_npload

COND = {0: "pronounced", 1: "inner", 2: "visualized"}
FS = 200.0


def one(pattern):
    hits = glob.glob(pattern) + glob.glob(pattern + ".*")
    return sorted(hits)[0]


def main(src, dst):
    for c in COND.values():
        os.makedirs(os.path.join(dst, c), exist_ok=True)
    for sd in sorted(glob.glob(os.path.join(src, "sub-*"))):
        sub = os.path.basename(sd)
        Xs, ev, rest, rb = [], [], [], []
        for ses in sorted(glob.glob(os.path.join(sd, "ses-*"))):
            s = os.path.basename(ses)
            e = mne.read_epochs(one(os.path.join(ses, f"{sub}_{s}_eeg-epo.fif")), verbose=False)
            e = e.resample(FS, verbose=False)
            a = np.asarray(safe_npload.load(one(os.path.join(ses, f"{sub}_{s}_events.dat"))))
            assert len(a) == len(e), (sub, s)
            Xs.append(e.get_data().astype(np.float32)); ev.append(a)
            b = mne.read_epochs(one(os.path.join(ses, f"{sub}_{s}_baseline-epo.fif")), verbose=False)
            r = b.resample(FS, verbose=False).get_data(picks=e.ch_names)[0].astype(np.float32)
            L = int(2 * FS)
            for i in range(0, r.shape[-1] - L + 1, L):
                rest.append(r[:, i:i + L]); rb.append(int(a[0, 3]))
            times = e.times
        X, a = np.concatenate(Xs), np.concatenate(ev)
        for code, name in COND.items():
            m = a[:, 2] == code
            np.savez(os.path.join(dst, name, f"{sub}.npz"), X=X[m], y=a[m, 1], block=a[m, 3], times=times,
                     rest=np.stack(rest), rest_block=np.array(rb), ch_names=np.array(e.ch_names),
                     labels=np.array(["up", "down", "right", "left"]))
        print(sub, X.shape, {n: int((a[:, 2] == c).sum()) for c, n in COND.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
