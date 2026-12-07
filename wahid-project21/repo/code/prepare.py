"""Build full-trial epochs for every participant and cache them (v6 methodology, Section III-B).

Per participant: all MEG channels, 1-40 Hz band-pass, resampled to 200 Hz, trials epoched
from -0.5 to 8 s around picture onset. Steps that are fitted (bad channels, scaling, rejection,
articulation subspace) are NOT applied here; they are fitted inside each fold on training data.

Trials run back-to-back every 8 s, so the -0.5-0 s "baseline" of most trials is the end of the
previous trial's overt-naming window. Clean rest segments are therefore also cached from the
pauses between blocks (rest_*), for use as the baseline of the articulation subspace and the
off-window check.

Output: derivatives/epochs/sub-<id>.npz with
    X (trials, channels, times) float32, times, ch_names, y (object code), block, tau (within-block
    position, 5 bins), file_index, first_in_block, rest (segments, channels, rest_len), rest_block

The band-pass is a fixed, label-free filter of the continuous recording (zero-phase FIR by
default, whose impulse response reaches about 1.6 s either side at the 1 Hz edge). --causal uses a
minimum-phase (causal) FIR instead, so that later activity such as overt naming cannot spread back
into earlier windows; it is used to test that the results do not depend on the filter.

Usage:
    python code/prepare.py data/zenodo_15789569/raw derivatives/epochs
    python code/prepare.py data/zenodo_15789569/raw derivatives/epochs_causal --causal
"""
import argparse
from pathlib import Path

import mne
import numpy as np

import events as ev

mne.set_log_level("ERROR")
BAND = (1.0, 40.0)
SFREQ = 200.0
TMIN, TMAX = -0.5, 8.0
N_TAU_BINS = 5
REST_S = 2.0  # length of each clean rest segment cut from inter-block pauses
REST_MARGIN_S = 1.0  # stay this far away from the surrounding trials


def rest_segments(raw, trials, sf):
    """Cut 2 s segments from pauses between blocks, away from any trial."""
    segs, seg_block = [], []
    ends = trials.groupby("block").onset.max() + ev.TRIAL_S
    starts = trials.groupby("block").onset.min()
    for b in ends.index[:-1]:
        t0, t1 = ends[b] + REST_MARGIN_S, starts[b + 1] + TMIN - REST_MARGIN_S
        t = t0
        while t + REST_S <= t1:
            segs.append((t, t + REST_S))
            seg_block.append(b)
            t += REST_S
    n = int(round(REST_S * sf))
    data = raw.get_data()
    out = [data[:, int(round(a * sf)):int(round(a * sf)) + n] for a, _ in segs]
    return (np.stack(out).astype(np.float32) if out else np.zeros((0, data.shape[0], n), np.float32),
            np.array(seg_block, dtype=int))


def prepare_participant(paths, phase="zero"):
    X, y, block, tau, file_idx, first, rest, rest_block = [], [], [], [], [], [], [], []
    block_offset, ch_names = 0, None
    for fi, path in enumerate(paths):
        raw = mne.io.read_raw_fif(path, preload=True)
        trials = ev.picture_events(raw)
        raw.pick("meg").filter(*BAND, phase=phase, n_jobs=8)
        if ch_names is None:
            ch_names = raw.ch_names
        assert raw.ch_names == ch_names, "channel order differs between files"
        samples = trials["sample"].values + raw.first_samp
        events = np.c_[samples, np.zeros_like(samples), trials.object_code.values]
        epochs = mne.Epochs(raw, events, tmin=TMIN, tmax=TMAX, baseline=None, preload=True,
                            reject_by_annotation=False).resample(SFREQ, npad="auto")
        if len(epochs) != len(trials):
            raise RuntimeError(f"{path.name}: {len(trials) - len(epochs)} trials fell off the edge")
        X.append(epochs.get_data().astype(np.float32))
        y.append(trials.object_code.values)
        block.append(trials.block.values + block_offset)
        pos = trials.trial_in_block.values - 1
        n_in_block = trials.groupby("block").trial.transform("size").values
        tau.append(np.minimum((pos * N_TAU_BINS) // n_in_block, N_TAU_BINS - 1))
        first.append(trials.trial_in_block.values == 1)
        file_idx.append(np.full(len(trials), fi))

        raw_ds = raw.copy().resample(SFREQ, npad="auto")
        r, rb = rest_segments(raw_ds, trials, SFREQ)
        rest.append(r)
        rest_block.append(rb + block_offset)
        block_offset += trials.block.max()
        times = epochs.times
    return dict(X=np.concatenate(X), times=times, ch_names=np.array(ch_names),
                y=np.concatenate(y), block=np.concatenate(block), tau=np.concatenate(tau),
                first_in_block=np.concatenate(first), file_index=np.concatenate(file_idx),
                rest=np.concatenate(rest), rest_block=np.concatenate(rest_block))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--causal", action="store_true", help="minimum-phase (causal) band-pass")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for sub_dir in sorted(p for p in args.raw_root.iterdir() if p.is_dir()):
        d = prepare_participant(sorted(sub_dir.glob("*.fif")), "minimum" if args.causal else "zero")
        np.savez(args.out / f"sub-{sub_dir.name}.npz", **d)
        print(f"sub-{sub_dir.name}: X={d['X'].shape} blocks={len(np.unique(d['block']))} "
              f"rest segments={len(d['rest'])}", flush=True)


if __name__ == "__main__":
    main()
