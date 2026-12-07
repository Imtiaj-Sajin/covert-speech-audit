"""Epochs of the FEIS dataset (Wellington & Clayton, 2019; Zenodo 10.5281/zenodo.3554128, ODC-BY).

21 English-speaking participants, 14-channel Emotiv EPOC+ at 256 Hz, 16 phonemes x 10 trials in one
fixed pseudo-random order shared by all participants (participant 12: 112 trials). Each trial is
stimulus (heard and seen, 5 s), articulator preparation (1 s), imagined speech ("thinking", 5 s),
overt speech (5 s), and rest (5 s). The stages of a trial are concatenated, band-passed 1-40 Hz
(zero-phase FIR as in the main analysis, or --causal), resampled to 200 Hz, and stored with time 0
at the onset of imagined speech. Blocks: five runs of consecutive trials, the units of the splits.

    python code/prepare_feis.py G:/ci_data/feis/scottwellington-FEIS-7e726fd/experiments derivatives/feis
"""
import argparse
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")
SF_IN, SF = 256.0, 200.0
STAGES = ["stimuli", "articulators", "thinking", "speaking", "resting"]
CH = ["F3", "FC5", "AF3", "F7", "T7", "P7", "O1", "O2", "P8", "T8", "F8", "AF4", "FC6", "F4"]
N_BLOCKS = 5


def participant(zpath, causal):
    with zipfile.ZipFile(zpath) as z:
        d = pd.read_csv(z.open("full_eeg.csv"))
    d = d.rename(columns={d.columns[0]: "t"})
    labels = sorted(d.Label.unique())
    X, y = [], []
    for ep, g in d.groupby("Epoch", sort=True):
        parts = [g[g.Stage == s] for s in STAGES]
        assert [len(p) for p in parts] == [1280, 256, 1280, 1280, 1280], ep
        x = np.concatenate([p[CH].to_numpy(np.float64) for p in parts]).T * 1e-6  # uV -> V
        x -= x.mean(1, keepdims=True)
        x = mne.filter.filter_data(x, SF_IN, 1.0, 40.0, phase="minimum" if causal else "zero", verbose=False)
        X.append(mne.filter.resample(x, up=SF, down=SF_IN, verbose=False).astype(np.float32))
        y.append(labels.index(g.Label.iloc[0]))
    X, y = np.stack(X), np.array(y)
    block = np.minimum(np.arange(len(y)) * N_BLOCKS // len(y), N_BLOCKS - 1) + 1
    times = np.arange(X.shape[-1]) / SF - 6.0  # imagined speech starts 6 s after stimulus onset
    win = {"stimulus": (-6.0, -1.0), "prepare": (-1.0, 0.0), "imagined": (0.0, 5.0),
           "overt": (5.0, 10.0), "rest": (10.0, 15.0)}
    return dict(X=X, y=y, block=block, times=times, ch_names=np.array(CH), labels=np.array(labels),
                win_names=np.array(list(win)), win_bounds=np.array(list(win.values())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--causal", action="store_true", help="minimum-phase band-pass")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for p in sorted(a.src.iterdir()):
        if not p.name.isdigit():  # the two Chinese-speaking participants have different stimuli
            continue
        d = participant(p / "full_eeg.zip", a.causal)
        np.savez_compressed(a.out / f"sub-{p.name}.npz", **d)
        print(p.name, d["X"].shape, np.bincount(d["y"]).tolist(), flush=True)


if __name__ == "__main__":
    main()
