"""Final test of v11, round 3, second conversion file (docs/v11_plan.md, R3-4 onward). Same rules as
code/v11_final_fetch3.py (imported, unchanged): fetch inside a private Kaggle kernel, epoch, delete each raw file;
per trial 1-40 Hz zero-phase and 200 Hz. Labels are only stored as y.

  aguilera  NEMAR nm000174 v1.0.4 (Aguilera-Rodriguez et al. 2025, CC-BY-NC-ND-4.0; research use, nothing
            redistributed). 15 participants, 2 sessions, BrainVision, 24 ch, 500 Hz. Each events.tsv row is one
            imagined repetition (onset in s; trial_type = avanzar/derecha/izquierda/retroceder); a cue gives
            3 consecutive repetitions 1.4 s apart. X = 0-1.4 s from each repetition onset, rest = the 1.0 s before
            it, y = word (alphabetical), cue = consecutive same-word triplet within a session.
            The two sessions are two paradigms, told apart label-free by the event rhythm: median onset gap < 2 s
            -> "traditional" (cue + beeps, 3 extracted repetitions per cue), otherwise "gamified" (Pac-Man maze,
            one imagined-speech step per trial). One row per paradigm: aguilera_traditional, aguilera_gamified.
            block = fold of StratifiedGroupKFold(10, shuffle=True, random_state=0) over cues within the row (all
            repetitions of a cue in the same fold; stratified by word): a trial-level split, reported as such.

    python v11_final_fetch4.py aguilera OUT SUB [SUB ...]
"""
import csv
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v11_final_fetch3 as f3  # noqa: E402

WORDS = ["avanzar", "derecha", "izquierda", "retroceder"]


def aguilera(out, subs):
    import mne
    from sklearn.model_selection import StratifiedGroupKFold
    mne.set_log_level("ERROR")
    N = "https://data.nemar.org/nm000174/v1.0.4"
    for s in subs:
        rows = {}
        for ss in (1, 2):
            b = f"{N}/sub-{s}/ses-{ss}/eeg/sub-{s}_ses-{ss}_task-imagery_run-0"
            try:
                ev = list(csv.DictReader(io.StringIO(f3.get(b + "_events.tsv").decode()), delimiter="\t"))
            except RuntimeError:
                continue
            d = f3.TMP / f"ag{s}_{ss}"
            for ext in ("_eeg.vhdr", "_eeg.vmrk", "_eeg.eeg"):
                f3.get(b + ext, d / (Path(b).name + ext))
            raw = mne.io.read_raw_brainvision(d / (Path(b).name + "_eeg.vhdr"), preload=True)
            raw.pick("eeg")
            fs = raw.info["sfreq"]
            data = raw.get_data() * 1e6
            del raw
            for f in d.iterdir():
                f.unlink()
            on = np.array([float(e["onset"]) for e in ev])
            w = [e["trial_type"].strip() for e in ev]
            cue, k = [], 0
            for i in range(len(w)):                                      # new cue when the word changes or after a gap
                if i and (w[i] != w[i - 1] or on[i] - on[i - 1] > 2.0 or cue.count(k) >= 3):
                    k += 1
                cue.append(k)
            i0, n = int(round(-1.0 * fs)), int(round(2.4 * fs))
            o = np.round(on * fs).astype(int)
            ok = (o + i0 >= 0) & (o + i0 + n <= data.shape[1]) & np.isin(w, WORDS)
            X = f3.resample_to_200(np.stack([data[:, j + i0:j + i0 + n] for j in o[ok]]), fs)
            tt = -1.0 + np.arange(X.shape[-1]) / 200.0
            row = "aguilera_traditional" if np.median(np.diff(on)) < 2.0 else "aguilera_gamified"
            if row in rows:
                print(f"sub-{s} ses-{ss}: second {row} session, not used", flush=True)
                continue
            rows[row] = (X[..., (tt >= -1e-9) & (tt < 1.4 - 1e-9)], X[..., (tt >= -1.0 - 1e-9) & (tt < -1e-9)],
                         np.array([WORDS.index(x) for x, g in zip(w, ok) if g]), ss * 1000 + np.array(cue)[ok])
            del data
        for row, (X, R, y, cue) in rows.items():
            fold = np.zeros(len(y), int)
            for j, (_, te) in enumerate(StratifiedGroupKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y, cue)):
                fold[te] = j
            f3.save(out, row, f"sub-{int(s):02d}", X, R, y, fold, np.round(np.arange(X.shape[-1]) / 200.0, 6), cue=cue)


if __name__ == "__main__":
    name, out, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    f3.TMP.mkdir(parents=True, exist_ok=True)
    {"aguilera": aguilera}[name](out, subs)
