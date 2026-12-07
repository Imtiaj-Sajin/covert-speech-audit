"""Final test of v11, round 3 (docs/v11_plan.md, "R3-3 Directional words"): fetch open EEG inside a Kaggle kernel,
epoch it and delete the raw file. Conversion only: labels are only stored as y.
All epochs: per trial mean removed, 1-40 Hz Butterworth(4) zero-phase, resampled to 200 Hz
(v11_final_fetch3.resample_to_200 = v11_final_convert.filt_resample).

  directional  Zenodo 20374418 (CC BY 4.0; Kostulin et al., Sci Data 13, 1195, 2026), "Inner Speech Dataset.zip".
               The authors' ICA-cleaned epochs preprocessed/<language>/subN/subN_epochs.fif (500 Hz, 38 EEG) are
               used. Labels from the authors' code (github AvedikEkiz/inner-speech-bci, utils/labels.py): suffix 1 =
               overt, suffix 2 = inner; GZ = rest/baseline; GO = block start; NEXT is Russian only and is not used,
               so both languages have the same 6 classes (back, down, forward, left, right, up; y in sorted order).
               X = 0 <= t < 1.0 s after the marker. rest = the GZ epochs, same samples (label-free whitener).
               Unit: an epoch belongs to the previous epoch's group if it has the same label and starts at most
               1.05 s after it (the authors' "atypical" participants, whose 1 s epochs are cut post hoc from one
               10-15 s block of repetitions; for the other participants every epoch is its own group). block =
               fold of StratifiedGroupKFold(10, shuffle=True, random_state=0) over these groups within the row,
               stratified by word: the trial-level ASU rule, with post-hoc cuts of one block never split.
               Participants: sub-ru01..ru12 (Russian subN), sub-es00..es09 (Spanish subN).
               Rows: directional_overt, directional_inner.

    python v11_final_fetch6.py directional OUT SUB [SUB ...]      (SUB like ru1, es0)
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v11_final_fetch3 as f3  # noqa: E402

WORDS = ["BACK", "DOWN", "FORWARD", "LEFT", "RIGHT", "UP"]
URL = "https://zenodo.org/api/records/20374418/files/Inner%20Speech%20Dataset.zip/content"


def directional(out, subs):
    import mne
    from sklearn.model_selection import StratifiedGroupKFold
    mne.set_log_level("ERROR")
    z = f3.TMP / "directional.zip"
    if not z.exists():
        f3.get(URL, z)
    Z = zipfile.ZipFile(z)
    names = Z.namelist()
    for s in subs:
        lang = {"ru": "russian", "es": "spanish"}[s[:2]]
        n = int(s[2:])
        member = [m for m in names if m.endswith(f"preprocessed/{lang}/sub{n}/sub{n}_epochs.fif")]
        if len(member) != 1:
            print(s, "epochs file not found:", member, flush=True)
            continue
        dst = Path(Z.extract(member[0], f3.TMP / "x"))
        ep = mne.read_epochs(str(dst), preload=True)
        dst.unlink()
        fs = ep.info["sfreq"]
        t = ep.times
        w = (t >= -1e-9) & (t < 1.0 - 1e-9)
        inv = {v: k for k, v in ep.event_id.items()}
        lab = np.array([inv[c] for c in ep.events[:, 2]])
        samp = ep.events[:, 0]
        data = ep.get_data(picks="eeg")[:, :, w] * 1e6
        print(s, "epochs", data.shape, "tmin", round(float(t[w][0]), 4), "tmax", round(float(t[w][-1]), 4), "fs", fs,
              "labels", {k: int((lab == k).sum()) for k in sorted(set(lab))}, flush=True)
        X = f3.resample_to_200(data, fs)
        del data, ep
        grp = np.zeros(len(lab), int)
        for i in range(1, len(lab)):
            same = lab[i] == lab[i - 1] and 0 < samp[i] - samp[i - 1] <= 1.05 * fs
            grp[i] = grp[i - 1] if same else grp[i - 1] + 1
        r = lab == "GZ"
        R = X[r] if r.sum() >= 10 else None
        sub = f"sub-{s[:2]}{n:02d}"
        for row, suf in (("directional_overt", "1"), ("directional_inner", "2")):
            m = np.array([any(l == wd + suf for wd in WORDS) for l in lab])
            if m.sum() == 0:
                continue
            y = np.array([WORDS.index(l[:-1]) for l in lab[m]])
            g = grp[m]
            fold = np.zeros(len(y), int)
            for j, (_, te) in enumerate(StratifiedGroupKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g)):
                fold[te] = j
            print(sub, row, "trials", len(y), "groups", len(np.unique(g)), flush=True)
            Xr = X[m]
            f3.save(out, row, sub, Xr.astype(np.float32), (R if R is not None else Xr).astype(np.float32), y, fold,
                    np.round(np.arange(X.shape[-1]) / 200.0, 6), group=g)
            if R is None:
                print(sub, row, "fewer than 10 GZ epochs: rest = task window", flush=True)
        del X


if __name__ == "__main__":
    f3.TMP.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "directional":
        directional(sys.argv[2], sys.argv[3:])
