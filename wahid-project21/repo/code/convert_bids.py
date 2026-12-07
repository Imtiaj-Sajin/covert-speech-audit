"""Convert the raw picture-naming FIF files to BIDS, with decoded trial events.

Each participant's recordings become sub-<id>/meg/sub-<id>_task-picturenaming_run-<n>_meg.fif
with an events.tsv holding one row per trial step (picture, action, silent, overt).

Usage:
    python code/convert_bids.py data/zenodo_15789569/raw data/bids
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, make_dataset_description, write_raw_bids
from mne_bids import write as mne_bids_write

import events as ev

mne.set_log_level("ERROR")

# The SHI system stores its sensors with coil type 11001, which MNE does not know. The units are
# T/m and SHI MEG descends from the Yokogawa/KIT axial-gradiometer design, so channels.tsv labels
# them as axial gradiometers. The recorded sensor information itself is not changed.
SHI_COIL = 11001
_coil_type = mne_bids_write.coil_type


def _coil_type_with_shi(info, idx, ch_type="n/a"):
    if info["chs"][idx]["coil_type"] == SHI_COIL:
        return "meggradaxial"
    return _coil_type(info, idx, ch_type)


mne_bids_write.coil_type = _coil_type_with_shi
TASK = "picturenaming"
LINE_FREQ = 50.0  # Tokyo mains; recordings show a strong 100 Hz harmonic
EVENT_IDS = {f"{step}/obj{code}": 10 * (i + 1) + code
             for i, step in enumerate(ev.STEPS) for code in range(2, 8)}


def convert(raw_path, bids_root, subject, run):
    raw = mne.io.read_raw_fif(raw_path, preload=False)
    raw.info["line_freq"] = LINE_FREQ
    steps = ev.step_events(ev.picture_events(raw))
    samples = np.round(steps.onset.values * raw.info["sfreq"]).astype(int) + raw.first_samp
    codes = steps.trial_type.map(EVENT_IDS).values
    events = np.c_[samples, np.zeros_like(samples), codes]

    bids_path = BIDSPath(subject=subject, task=TASK, run=run, datatype="meg", root=bids_root)
    write_raw_bids(raw, bids_path, events=events, event_id=EVENT_IDS, overwrite=True,
                   verbose=False)
    # Add block / trial columns that BIDS events.tsv does not carry by default
    tsv = bids_path.copy().update(suffix="events", extension=".tsv").fpath
    written = pd.read_csv(tsv, sep="\t")
    for col in ["duration", "block", "trial", "trial_in_block", "object_code", "step", "cue_source"]:
        written[col] = steps[col].values
    written.to_csv(tsv, sep="\t", index=False, na_rep="n/a")
    print(f"sub-{subject} run-{run}: {len(steps) // 4} trials -> {bids_path.fpath.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("bids_root", type=Path)
    args = parser.parse_args()

    for sub_dir in sorted(p for p in args.raw_root.iterdir() if p.is_dir()):
        for run, path in enumerate(sorted(sub_dir.glob("*.fif")), start=1):
            convert(path, args.bids_root, sub_dir.name, run)

    make_dataset_description(
        path=args.bids_root, name="MEG picture naming (BIDS conversion)", dataset_type="derivative",
        authors=["Dmitry Patashov"], data_license="CC-BY-4.0",
        references_and_links=["https://doi.org/10.5281/zenodo.15789569",
                              "https://doi.org/10.1007/s10439-026-04093-x"],
        source_datasets=[{"DOI": "10.5281/zenodo.15789569"}], overwrite=True)


if __name__ == "__main__":
    main()
