"""Nieto BioSemi-128 (A1..D32) -> 10-05 names, the logged rule (infomax_plan, 2026-12-06T02:46):
each channel takes its nearest 10-05 position (3-D, head frame of the two standard montages); one channel
per label, the nearest wins; the others are dropped. Old duplicates (T3..T6) and ear/mastoid labels excluded.

    python code/forward_k_nieto_map.py ../data_nieto/inner ../data_nieto_fm/inner
"""
import glob
import sys
from pathlib import Path

import mne
import numpy as np


def head_pos(montage_name, names=None):
    m = mne.channels.make_standard_montage(montage_name)
    names = list(names) if names is not None else m.ch_names
    info = mne.create_info(names, 200.0, "eeg")
    info.set_montage(m)
    return names, np.array([c["loc"][:3] for c in info["chs"]])


def mapping(ch_names):
    bn, bp = head_pos("biosemi128", ch_names)
    skip = {"T3", "T4", "T5", "T6", "A1", "A2", "M1", "M2"}
    std = [n for n in mne.channels.make_standard_montage("standard_1005").ch_names if n not in skip]
    ln, lp = head_pos("standard_1005", std)
    D = np.linalg.norm(bp[:, None] - lp[None], axis=2)
    lab = D.argmin(1)
    keep = {}
    for i in np.argsort(D.min(1)):
        keep.setdefault(ln[lab[i]], int(i))
    idx = sorted(keep.values())
    return idx, [ln[lab[i]] for i in idx], D.min(1)[idx]


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(src / "sub-*.npz"))):
        d = dict(np.load(f))
        idx, names, dist = mapping([str(c) for c in d["ch_names"]])
        d["X"], d["ch_names"] = d["X"][:, idx], np.array(names)
        np.savez(dst / Path(f).name, **d)
    print(f"channels kept {len(idx)}/128 | distance mm median {1000 * np.median(dist):.1f} max {1000 * dist.max():.1f}")
    print(" ".join(names))
