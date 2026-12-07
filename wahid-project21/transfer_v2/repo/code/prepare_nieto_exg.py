"""Ocular control for the Nieto inner-speech EEG (audit, C4 for eyes).

Writes two variants of the inner-speech epochs in the format of code/prepare_external.py:
  derivatives/nieto_eog       the four EOG channels alone (EXG3-6: horizontal and vertical EOG)
  derivatives/nieto_eogfree   the 128 EEG channels with the EOG regressed out (least squares, one
                              set of weights per participant fitted on all samples; label-free)
Trial order, labels and sessions are those of derivatives/nieto.

    python code/prepare_nieto_exg.py G:/ci_data/nieto_ds003626/derivatives derivatives
"""
import sys
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")
SF = 200.0
EOG = slice(2, 6)


def main(root, out):
    root, out = Path(root), Path(out)
    for d in ("nieto_eog", "nieto_eogfree"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for sub in sorted(p for p in root.glob("sub-*") if len(list(p.glob("ses-*/*_events.dat"))) == 3):
        X, E, ev = [], [], []
        for ses in sorted(sub.glob("ses-*")):
            stem = f"{sub.name}_{ses.name}"
            X.append(mne.read_epochs(ses / f"{stem}_eeg-epo.fif").resample(SF).get_data().astype(np.float32))
            ep = mne.read_epochs(ses / f"{stem}_exg-epo.fif").resample(SF)
            E.append(ep.get_data()[:, EOG].astype(np.float32))
            ev.append(np.load(ses / f"{stem}_events.dat", allow_pickle=True))
            times = ep.times
        X, E, ev = np.concatenate(X), np.concatenate(E), np.concatenate(ev)
        inner = ev[:, 2] == 1
        X, E, y, block = X[inner], E[inner], ev[inner, 1], ev[inner, 3]
        ref = np.load(out / "nieto" / f"{sub.name}.npz")
        assert np.array_equal(ref["y"], y) and np.array_equal(ref["block"], block), sub.name
        Xf, Ef = X.transpose(1, 0, 2).reshape(X.shape[1], -1), E.transpose(1, 0, 2).reshape(E.shape[1], -1)
        Xf = Xf - Xf.mean(1, keepdims=True); Ef = Ef - Ef.mean(1, keepdims=True)
        B = np.linalg.lstsq(Ef.T, Xf.T, rcond=None)[0]  # EOG -> EEG weights
        clean = (Xf - B.T @ Ef).reshape(X.shape[1], *X.shape[::2]).transpose(1, 0, 2).astype(np.float32)
        common = dict(y=y, block=block, times=times)
        np.savez(out / "nieto_eog" / f"{sub.name}.npz", X=E, **common)
        np.savez(out / "nieto_eogfree" / f"{sub.name}.npz", X=clean, **common)
        print(sub.name, X.shape, E.shape, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
