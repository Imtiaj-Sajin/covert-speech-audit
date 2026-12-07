"""Summarise the raw FIF recordings: channels, sampling rate, duration, and candidate trigger channels.

Usage:
    python code/inspect_raw.py data/zenodo_15789569/raw
"""
import sys
from collections import Counter
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")


def summarise(path):
    raw = mne.io.read_raw_fif(path, preload=False, allow_maxshield=True)
    info = raw.info
    types = Counter(raw.get_channel_types())
    print(f"\n== {path.name}")
    print(f"  sfreq={info['sfreq']} Hz  duration={raw.times[-1]:.1f} s  n_chan={info['nchan']}")
    print(f"  channel types: {dict(types)}")
    print(f"  bads: {info['bads']}  highpass={info['highpass']}  lowpass={info['lowpass']}")
    non_data = [ch for ch, t in zip(raw.ch_names, raw.get_channel_types())
                if t not in ("mag", "grad")]
    print(f"  non-MEG channels: {non_data}")
    return raw, non_data


def describe_channel(raw, name, max_s=120.0):
    """Report value range and level structure of a candidate trigger channel."""
    stop = min(raw.n_times, int(max_s * raw.info["sfreq"]))
    x = raw.get_data(picks=[name], stop=stop)[0]
    lo, hi = np.percentile(x, [1, 99])
    levels = np.unique(np.round(x / (np.abs(x).max() or 1), 2))
    print(f"    {name}: min={x.min():.3g} max={x.max():.3g} p1={lo:.3g} p99={hi:.3g} "
          f"n_levels(rounded)={len(levels)}")


def main():
    root = Path(sys.argv[1])
    files = sorted(root.rglob("*.fif"))
    print(f"{len(files)} FIF files")
    for f in files:
        print(" ", f.relative_to(root), f"{f.stat().st_size / 1e6:.0f} MB")
    raw, non_data = summarise(files[0])
    for ch in non_data:
        describe_channel(raw, ch)


if __name__ == "__main__":
    main()
