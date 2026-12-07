"""Pronounced-word epochs of the Nieto EEG, as an out-of-sample positive control for AlignEEG.

The same epochs, resampling and channel set as derivatives/nieto (inner speech), restricted to the
pronounced condition (condition code 0 in the dataset's events files): four words, three sessions
(the unit of the split). Written in the format of code/prepare_external.py.

    python code/prepare_nieto_pronounced.py G:/ci_data/nieto_ds003626/derivatives derivatives/nieto_pronounced
"""
import sys
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")
SF = 200.0
PRONOUNCED = 0


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for sub in sorted(p for p in root.glob("sub-*") if len(list(p.glob("ses-*/*_events.dat"))) == 3):
        X, ev = [], []
        for ses in sorted(sub.glob("ses-*")):
            stem = f"{sub.name}_{ses.name}"
            ep = mne.read_epochs(ses / f"{stem}_eeg-epo.fif").resample(SF)
            X.append(ep.get_data().astype(np.float32))
            ev.append(np.load(ses / f"{stem}_events.dat", allow_pickle=True))
            times = ep.times
        X, ev = np.concatenate(X), np.concatenate(ev)
        keep = ev[:, 2] == PRONOUNCED
        np.savez(out / f"{sub.name}.npz", X=X[keep], y=ev[keep, 1].astype(int), block=ev[keep, 3].astype(int),
                 times=times)
        print(sub.name, X[keep].shape, np.bincount(ev[keep, 1].astype(int)).tolist(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
