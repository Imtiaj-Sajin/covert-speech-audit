"""Epochs of the Chisco imagined-speech EEG dataset (Zhang et al., 2024, Sci. Data; OpenNeuro ds005170, CC0).

Five participants, 125 EEG channels plus vertical and horizontal EOG at 1 kHz, 45 runs each over 5-6
days. Each trial shows a Chinese sentence for 5 s (reading), then a blank screen for 3.3 s during which
the participant imagines saying it, then 1.8 s of rest. Labels: the sentence's semantic category
(39 classes) from json/textmaps.json; the sentence order of run N is textdataset/split_data_N.xlsx,
and its length must equal the number of trial events of the run. Each run is band-passed 1-40 Hz
(zero-phase FIR, or --causal), resampled to 100 Hz and epoched from -1 to 8.3 s around the onset of
reading (imagined speech: 5-8.3 s; the window before reading is the end of the previous rest).
Stored as float16 to keep each participant at about 1.5 GB. Blocks: recording days (sessions).

    python code/prepare_chisco.py G:/ci_data/chisco_raw G:/ci_data/chisco_deriv/chisco --sub sub-01
"""
import argparse
import json
import re
from pathlib import Path

import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")
SF = 100.0
T0, T1 = -1.0, 8.3
EOG = ["VEO", "HEO"]
DROP = ["EKG", "EMG", "Trigger"]


def run_number(path):
    return int(re.search(r"_run-0*(\d+)_", path.name).group(1))


def participant(root, sub, causal):
    textmap = json.load(open(root / "json" / "textmaps.json", encoding="utf-8"))
    X, E, y, session, run_id = [], [], [], [], []
    for f in sorted((root / sub).glob("ses-*/eeg/*_eeg.edf"), key=run_number):
        r = run_number(f)
        sent = pd.read_excel(root / "textdataset" / f"split_data_{r}.xlsx").iloc[:, 0].astype(str).str.strip()
        raw = mne.io.read_raw_edf(f, preload=True)
        on = raw.annotations.onset[raw.annotations.description == "100"]
        if len(on) != len(sent):
            print(f"  run {r}: {len(on)} events but {len(sent)} sentences, skipped", flush=True)
            continue
        raw.filter(1.0, 40.0, phase="minimum" if causal else "zero", picks="all")
        raw.resample(SF)
        eeg = raw.copy().drop_channels(EOG + DROP).get_data()
        eog = raw.copy().pick(EOG).get_data()
        i0, n = int(round(T0 * SF)), int(round((T1 - T0) * SF))
        for o, s in zip(np.round(on * SF).astype(int), sent):
            if s not in textmap or o + i0 < 0 or o + i0 + n > eeg.shape[1]:
                continue
            X.append(eeg[:, o + i0:o + i0 + n]); E.append(eog[:, o + i0:o + i0 + n])
            y.append(int(textmap[s])); session.append(int(f.parts[-3].split("-")[1])); run_id.append(r)
        print(f"  run {r}: {len(sent)} trials", flush=True)
    X, E = np.stack(X).astype(np.float16), np.stack(E).astype(np.float16)
    times = T0 + np.arange(X.shape[-1]) / SF
    common = dict(y=np.array(y), block=np.array(session), run=np.array(run_id), times=times)
    return dict(X=X, ch_names=np.array([c for c in raw.ch_names if c not in EOG + DROP]), **common), dict(X=E, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sub", nargs="+", required=True)
    ap.add_argument("--causal", action="store_true")
    a = ap.parse_args()
    out_eog = a.out.with_name(a.out.name + "_eog")
    a.out.mkdir(parents=True, exist_ok=True); out_eog.mkdir(parents=True, exist_ok=True)
    for sub in a.sub:
        eeg, eog = participant(a.root, sub, a.causal)
        np.savez(a.out / f"{sub}.npz", **eeg)
        np.savez(out_eog / f"{sub}.npz", **eog)
        print(sub, eeg["X"].shape, "classes", len(np.unique(eeg["y"])), "sessions", np.unique(eeg["block"]).tolist(), flush=True)


if __name__ == "__main__":
    main()
