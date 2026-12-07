"""Filter control: band-pass each trial on a segment that ends at the overt cue (6.0 s).

The main epochs are cut from the continuous recording after a zero-phase 1-40 Hz band-pass, whose
impulse response reaches about 1.6 s either side, so activity after the overt cue can spread back
into the silent-naming window; a causal filter instead smears earlier steps forward. Here the same
zero-phase band-pass is applied to each trial's raw segment from -3.5 s (room for the filter to
settle) to 6.0 s, padded by reflection, so nothing after 6.0 s can enter any earlier window. Times
from 6.0 s on (overt window, needed for the articulation subspace) are copied from the main epochs.

    python code/prepare_cropped.py data/zenodo_15789569/raw derivatives/epochs derivatives/epochs_crop6
"""
import argparse
from pathlib import Path

import mne
import numpy as np

import events as ev
from prepare import BAND, SFREQ

mne.set_log_level("ERROR")
PRE_S, END_S = 3.5, 6.0


def cropped(path):
    raw = mne.io.read_raw_fif(path, preload=True)
    trials = ev.picture_events(raw)
    raw.pick("meg")
    sf = raw.info["sfreq"]
    data, out = raw.get_data(), []
    for s in trials["sample"].values:
        a, b = s - int(PRE_S * sf), s + int(END_S * sf)
        seg = data[:, max(a, 0):b]
        if a < 0:  # first trial close to the start of the file: repeat the first sample
            seg = np.pad(seg, ((0, 0), (-a, 0)), mode="edge")
        seg = mne.filter.filter_data(seg, sf, *BAND, phase="zero", pad="reflect_limited")
        out.append(mne.filter.resample(seg, down=sf / SFREQ, npad="auto"))
    return np.stack(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for sub_dir in sorted(p for p in a.raw_root.iterdir() if p.is_dir()):
        d = dict(np.load(a.epochs / f"sub-{sub_dir.name}.npz"))
        seg = np.concatenate([cropped(f) for f in sorted(sub_dir.glob("*.fif"))])
        t_seg = -PRE_S + np.arange(seg.shape[-1]) / SFREQ
        keep = d["times"] < END_S - 1e-9
        idx = np.searchsorted(np.round(t_seg, 6), np.round(d["times"][keep], 6))
        assert seg.shape[0] == d["X"].shape[0] and np.allclose(t_seg[idx], d["times"][keep])
        d["X"][..., keep] = seg[..., idx]
        np.savez(a.out / f"sub-{sub_dir.name}.npz", **d)
        print(f"sub-{sub_dir.name}: {seg.shape[0]} trials, cropped filter up to {END_S} s", flush=True)


if __name__ == "__main__":
    main()
