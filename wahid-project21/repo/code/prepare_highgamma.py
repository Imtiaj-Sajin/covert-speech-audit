"""High-gamma (70-150 Hz) envelope epochs of the MEG picture-naming data, for the information-maximisation
analysis (code/infomax_decode.py). Same trials, blocks and labels as code/prepare.py; the continuous MEG is
notch-filtered at the line frequency and its harmonics (50 or 60 Hz, detected from the spectrum), band-passed
70-150 Hz (zero-phase FIR), its Hilbert envelope is taken, low-passed at 20 Hz and resampled to 50 Hz, and
epoched from -0.5 to 8 s around picture onset. No step uses labels.

    python code/prepare_highgamma.py data/zenodo_15789569/raw derivatives/epochs_hg
"""
import argparse
from pathlib import Path

import mne
import numpy as np

import events as ev
from prepare import TMIN, TMAX

mne.set_log_level("ERROR")
BAND = (70.0, 150.0)
SF_OUT = 50.0


def line_frequency(raw):
    psd = raw.compute_psd(fmin=45, fmax=65, n_fft=4096, picks="meg").get_data().mean(0)
    f = np.linspace(45, 65, psd.size)
    def peak(f0):
        return psd[np.abs(f - f0) < 0.6].max() / np.median(psd)
    return 50.0 if peak(50) > peak(60) else 60.0


def prepare_participant(paths):
    X, y, block, ch_names, block_offset, info = [], [], None, 0, 0, {}
    blocks = []
    for path in paths:
        raw = mne.io.read_raw_fif(path, preload=True)
        trials = ev.picture_events(raw)
        raw.pick("meg")
        sf = raw.info["sfreq"]
        lf = line_frequency(raw)
        info = dict(sfreq_raw=sf, line=lf)
        raw.notch_filter(np.arange(lf, min(sf / 2 - 1, 4 * lf + 1), lf), n_jobs=4)
        raw.filter(*BAND, n_jobs=4)
        raw.apply_hilbert(envelope=True, n_jobs=4)
        raw.filter(None, 20.0, n_jobs=4)
        if ch_names is None:
            ch_names = raw.ch_names
        samples = trials["sample"].values + raw.first_samp
        events = np.c_[samples, np.zeros_like(samples), trials.object_code.values]
        ep = mne.Epochs(raw, events, tmin=TMIN, tmax=TMAX, baseline=None, preload=True,
                        reject_by_annotation=False).resample(SF_OUT, npad="auto")
        X.append(ep.get_data().astype(np.float32))
        y.append(trials.object_code.values)
        blocks.append(trials.block.values + block_offset)
        block_offset += trials.block.max()
        times = ep.times
    return dict(X=np.concatenate(X), times=times, ch_names=np.array(ch_names), y=np.concatenate(y),
                block=np.concatenate(blocks), sfreq_raw=info["sfreq_raw"], line=info["line"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for sub_dir in sorted(p for p in a.raw_root.iterdir() if p.is_dir()):
        d = prepare_participant(sorted(sub_dir.glob("*.fif")))
        np.savez(a.out / f"sub-{sub_dir.name}.npz", **d)
        print(f"sub-{sub_dir.name}: X={d['X'].shape} blocks={len(np.unique(d['block']))} "
              f"raw sfreq={d['sfreq_raw']} line={d['line']} Hz", flush=True)


if __name__ == "__main__":
    main()
