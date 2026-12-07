"""Epochs of the KaraOne dataset (Zhao & Rudzicz, ICASSP 2015; free for academic use).

14 participants, 62-channel EEG (Neuroscan Quick-Cap) at 1 kHz with vertical and horizontal EOG,
11 prompts (7 phonemes/syllables and 4 words), about 12 trials each in random order. Each trial is
rest (5 s), prompt shown and heard with articulator preparation (about 2 s), imagined speech (5 s),
and overt speech (about 2 s). The raw .cnt is band-passed 1-40 Hz on the continuous recording
(zero-phase FIR as in the main analysis, or --causal), resampled to 200 Hz, and epoched around
the imagined-speech onset (epoch_inds.mat, thinking_inds) from -7 to 7.5 s. Blocks: five runs of
consecutive trials within each of the two sections (phonemes first, then words). Writes <out>/sub-<id>.npz (EEG) and <out>_eog/sub-<id>.npz (VEO, HEO).

    python code/prepare_karaone.py G:/ci_data/karaone G:/ci_data/karaone_deriv/karaone
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio

mne.set_log_level("ERROR")
SF = 200.0
T0, T1 = -7.0, 7.5
DROP = ["M1", "M2", "VEO", "HEO", "EKG", "EMG", "Trigger"]
N_BLOCKS = 5


def participant(d, causal):
    raw = mne.io.read_raw_cnt(next(d.glob("*.cnt")), preload=True, data_format="int32")
    raw.filter(1.0, 40.0, phase="minimum" if causal else "zero", picks="all")
    sf0 = raw.info["sfreq"]
    onsets = np.array([x.ravel()[0] for x in sio.loadmat(d / "epoch_inds.mat")["thinking_inds"].ravel()]) - 1
    labels = [l.strip() for l in open(d / "kinect_data" / "labels.txt") if l.strip()]
    assert len(labels) == len(onsets), (d.name, len(labels), len(onsets))
    eeg = raw.copy().drop_channels(DROP).get_data()
    eog = raw.copy().pick(["VEO", "HEO"]).get_data()
    i0, n = int(round(T0 * sf0)), int(round((T1 - T0) * sf0))
    ok = [(o + i0 >= 0) and (o + i0 + n <= eeg.shape[1]) for o in onsets]
    on = onsets[ok]
    cut = lambda A: np.stack([A[:, o + i0:o + i0 + n] for o in on])
    X = mne.filter.resample(cut(eeg), up=SF, down=sf0, verbose=False).astype(np.float32)
    E = mne.filter.resample(cut(eog), up=SF, down=sf0, verbose=False).astype(np.float32)
    names = sorted(set(labels))
    y = np.array([names.index(l) for l, k in zip(labels, ok) if k])
    # phonemes/syllables were presented first, then the four words, each section in random order;
    # block k is the k-th run of consecutive trials within each section, so every fold has every prompt
    word = np.array([not n.startswith("/") for n in np.array(names)[y]])
    block = np.zeros(len(y), int)
    for sec in (False, True):
        idx = np.flatnonzero(word == sec)
        block[idx] = np.minimum(np.arange(len(idx)) * N_BLOCKS // max(len(idx), 1), N_BLOCKS - 1) + 1
    times = T0 + np.arange(X.shape[-1]) / SF
    common = dict(y=y, block=block, times=times, labels=np.array(names))
    return dict(X=X, ch_names=np.array([c for c in raw.ch_names if c not in DROP]), **common), dict(X=E, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--causal", action="store_true", help="minimum-phase band-pass")
    a = ap.parse_args()
    out_eog = a.out.with_name(a.out.name + "_eog")
    a.out.mkdir(parents=True, exist_ok=True)
    out_eog.mkdir(parents=True, exist_ok=True)
    for d in sorted(p.parent for p in a.src.rglob("epoch_inds.mat")):
        eeg, eog = participant(d, a.causal)
        np.savez(a.out / f"sub-{d.name}.npz", **eeg)
        np.savez(out_eog / f"sub-{d.name}.npz", **eog)
        print(d.name, eeg["X"].shape, np.bincount(eeg["y"]).tolist(), flush=True)


if __name__ == "__main__":
    main()
