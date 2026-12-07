"""Speech onset of overt naming from the voice-key pulse (code 2 after each picture).

One row per trial, in the order of the cached epochs (files sorted, trials in time order), so
that row i belongs to trial i of derivatives/epochs/sub-<id>.npz. Also reports, per participant,
how often speech began before 6.0 and 6.2 s (inside or at the edge of the silent-naming window)
and whether the lag differs between objects (Kruskal-Wallis).

    python code/speech_onset.py data/zenodo_15789569/raw derivatives/epochs --out results/speech_onset.csv
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.stats import kruskal

import events as ev

mne.set_log_level("ERROR")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/speech_onset.csv"))
    a = ap.parse_args()
    rows = []
    for sub_dir in sorted(p for p in a.raw_root.iterdir() if p.is_dir()):
        lags, codes = [], []
        for f in sorted(sub_dir.glob("*.fif")):
            raw = mne.io.read_raw_fif(f, preload=False).pick(ev.STIM).load_data()
            tr = ev.picture_events(raw)
            lags.append(ev.speech_onsets(raw, tr))
            codes.append(tr.object_code.values)
        lags, codes = np.concatenate(lags), np.concatenate(codes)
        y = np.load(a.epochs / f"sub-{sub_dir.name}.npz")["y"]
        assert np.array_equal(y, codes), f"{sub_dir.name}: trial order differs from the epochs"
        for i, (lag, c) in enumerate(zip(lags, codes)):
            rows.append(dict(participant=f"sub-{sub_dir.name}", trial=i, object_code=c, onset_s=lag))
        ok = ~np.isnan(lags)
        groups = [lags[ok & (codes == c)] for c in np.unique(codes[ok])]
        print(f"sub-{sub_dir.name}: detected {ok.sum()}/{len(lags)}, median {np.nanmedian(lags):.2f} s, "
              f"<6.0 s {np.mean(lags[ok] < 6.0):.1%}, <6.2 s {np.mean(lags[ok] < 6.2):.1%}, "
              f"object effect p={kruskal(*groups).pvalue:.2g}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
