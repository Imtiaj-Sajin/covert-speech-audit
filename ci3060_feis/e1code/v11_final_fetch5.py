"""Final test of v11, round 3, third conversion file (docs/v11_plan.md, R3-7 ds008809). Same rules as
code/v11_final_fetch3.py (imported, unchanged): fetch inside a private Kaggle kernel, epoch, delete each raw file;
per trial 1-40 Hz zero-phase and 200 Hz. Labels are only stored as y.

  ds008809  OpenNeuro ds008809 (CC0), ChineseInnerSpeech-HI, 13 participants, ses-audio and ses-visual, word runs
            01-05 (BrainVision, 63 ch, 1000 Hz). A trial = S100 (trial start; absent before the first trial of a
            run), then 5 cue (S 60 audio / S 66 visual) + word-code pairs 1.75 s apart. Word code: visual S 1-S 20;
            audio S1xx/S2xx (hundreds digit = speaker gender), word = code mod 100. Trials are runs of 5 identical
            word codes; a group that is not 5 identical codes is dropped. Per trial: -6.0..+14.0 s from the first
            word code. Rows (per session):
              <ses>_imagery  each of the 5 word-code events, 0-1.5 s (the authors' imagery epochs: eeg_preprocess.py
                             anchors "first_imagery_onset", WORD_CROP_TMAX = 1.5 s); 5 samples per trial, all in the
                             trial's run
              <ses>_post     0.5-5.5 s after the 5th word code (silent period before the next trial), one per trial
            rest = -2.0..-0.5 s before S100 (S100 taken at first word code - 3.0 s when absent; a rest window
            not fully inside the epoch is not used); block = run (1-5).

  tesscco   Kaggle dataset rubensansegundoherna/tesscco (CC BY 4.0), mounted read-only in the kernel. Native speakers
            (Native/Pre-processed/Subject_XX/Session_YY/): Correct_epochs.set (EEGLAB epochs, all 200 epochs of the
            session) with Correct_labels.csv in the same order (epoch count must match, else the session is
            skipped). Rows tesscco_overt (os_cs = os) and tesscco_covert (cs); y = Command (10 commands, sorted
            names); block = 2*(session index) + (EventPosition > 5), i.e. session x (rounds 1-5 | 6-10).
            X = the whole released epoch, times re-based to start at 0; no separate rest (the run uses the
            task window as the label-free whitener, rest = "0:T"). If Correct_epochs cannot be read as epochs,
            Clean_epochs/Clean_labels are used and the log says so.

    python v11_final_fetch5.py ds008809 OUT SES SUB [SUB ...]
    python v11_final_fetch5.py tesscco OUT ROOT
"""
import csv
import io
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v11_final_fetch3 as f3  # noqa: E402

S3 = "https://s3.amazonaws.com/openneuro.org/ds008809"


def code(tt):
    m = re.match(r"Stimulus/S\s*(\d+)$", tt.strip())
    return int(m.group(1)) if m else None


def ds008809(out, ses, subs):
    import mne
    mne.set_log_level("ERROR")
    cue = 60 if ses == "audio" else 66
    for sub in subs:
        acc = {r: ([], [], [], []) for r in ("imagery", "post")}
        for run in range(1, 6):
            b = f"{S3}/{sub}/ses-{ses}/eeg/{sub}_ses-{ses}_task-{ses}_acq-word_run-{run:02d}"
            try:
                ev = list(csv.DictReader(io.StringIO(f3.get(b + "_events.tsv").decode("utf-8-sig")), delimiter="\t"))
            except RuntimeError:
                print(sub, ses, "run", run, "missing", flush=True)
                continue
            d = f3.TMP / f"{sub}_{ses}_{run}"
            for ext in ("_eeg.vhdr", "_eeg.vmrk", "_eeg.eeg"):
                f3.get(b + ext, d / (Path(b).name + ext))
            raw = mne.io.read_raw_brainvision(d / (Path(b).name + "_eeg.vhdr"), preload=True)
            raw.pick("eeg")
            fs = raw.info["sfreq"]
            data = raw.get_data() * 1e6
            del raw
            for f in d.iterdir():
                f.unlink()
            starts = [float(e["onset"]) for e in ev if code(e["trial_type"]) == 100]
            words = [(float(e["onset"]), code(e["trial_type"])) for e in ev
                     if code(e["trial_type"]) not in (None, 100, cue)]
            i, trials = 0, []
            while i < len(words):
                grp = words[i:i + 5]
                if len(grp) == 5 and len({c for _, c in grp}) == 1 and grp[-1][0] - grp[0][0] < 8.0:
                    trials.append(grp); i += 5
                else:
                    print(sub, ses, run, "dropped event at", round(words[i][0], 2), flush=True); i += 1
            i0, n = int(round(-6.0 * fs)), int(round(20.0 * fs))
            X, keep = [], []
            for k, grp in enumerate(trials):
                o = int(round(grp[0][0] * fs))
                if o + i0 >= 0 and o + i0 + n <= data.shape[1]:
                    X.append(data[:, o + i0:o + i0 + n]); keep.append(k)
            if not X:
                continue
            X = f3.resample_to_200(np.stack(X), fs)
            tt = -6.0 + np.arange(X.shape[-1]) / 200.0
            for j, k in enumerate(keep):
                grp = trials[k]; t0 = grp[0][0]
                y = grp[0][1] % 100
                if not 1 <= y <= 20:
                    continue
                s100 = [s for s in starts if t0 - 4.0 < s < t0]
                s0 = (s100[-1] if s100 else t0 - 3.0) - t0
                r = (tt >= s0 - 2.0 - 1e-9) & (tt < s0 - 0.5 - 1e-9)
                for (te, _) in grp:
                    w = (tt >= te - t0 - 1e-9) & (tt < te - t0 + 1.5 - 1e-9)
                    acc["imagery"][0].append(X[j][:, w][:, :300])
                    if r.sum() >= 300:
                        acc["imagery"][1].append(X[j][:, r][:, :300])
                    acc["imagery"][2].append(y - 1); acc["imagery"][3].append(run)
                w = (tt >= grp[-1][0] - t0 + 0.5 - 1e-9) & (tt < grp[-1][0] - t0 + 5.5 - 1e-9)
                acc["post"][0].append(X[j][:, w][:, :1000])
                if r.sum() >= 300:
                    acc["post"][1].append(X[j][:, r][:, :300])
                acc["post"][2].append(y - 1); acc["post"][3].append(run)
            del data, X
        for r, (Xs, Rs, ys, bs) in acc.items():
            if len(set(bs)) < 3:
                print(sub, ses, r, "runs", sorted(set(bs)), "< 3: not written", flush=True)
                continue
            Xa = np.stack(Xs)
            f3.save(out, f"ds008809_{ses}_{r}", sub, Xa, np.stack(Rs), np.array(ys), np.array(bs),
                    np.round(np.arange(Xa.shape[-1]) / 200.0, 6))


def tesscco(out, root):
    import glob
    import mne
    import pandas as pd
    mne.set_log_level("ERROR")
    subs = sorted(glob.glob(f"{root}/**/Native/Pre-processed/Subject_*", recursive=True))
    print("native participants", len(subs), flush=True)
    for sd in subs:
        rows = {"tesscco_overt": ([], [], [], []), "tesscco_covert": ([], [], [], [])}
        commands = None
        for si, sess in enumerate(sorted(glob.glob(f"{sd}/Session_*"))):
            ep, lab = None, None
            for kind in ("Correct", "Clean"):
                try:
                    e = mne.read_epochs_eeglab(f"{sess}/{kind}_epochs.set")
                    L = pd.read_csv(f"{sess}/{kind}_labels.csv")
                    if len(e) != len(L):
                        print(sess, kind, "epochs", len(e), "labels", len(L), "mismatch", flush=True)
                        continue
                    ep, lab = e, L
                    if kind == "Clean":
                        print(sess, "Correct_epochs unreadable or mismatched: using Clean_", flush=True)
                    break
                except Exception as ex:                                 # noqa: BLE001
                    print(sess, kind, "unreadable:", type(ex).__name__, str(ex)[:120], flush=True)
            if ep is None:
                continue
            fs = ep.info["sfreq"]
            X = f3.resample_to_200(ep.get_data(picks="eeg") * 1e6, fs)
            print(Path(sess).parent.name, Path(sess).name, "epochs", X.shape, "tmin", ep.tmin, "tmax", ep.tmax, "fs", fs, flush=True)
            # A4: Correct_labels.csv has no os_cs/Command columns; both are encoded in EventType as <Command>_<os|cs>
            et = lab["EventType"].astype(str).str.strip()
            lab = lab.assign(os_cs=et.str.rsplit("_", n=1).str[1], Command=et.str.rsplit("_", n=1).str[0])
            commands = sorted(lab["Command"].unique()) if commands is None else commands
            for row, mode in (("tesscco_overt", "os"), ("tesscco_covert", "cs")):
                m = (lab["os_cs"].astype(str).str.strip() == mode).to_numpy()
                c = lab["Command"].astype(str).str.strip()[m]
                ok = c.isin(commands).to_numpy()
                rows[row][0].append(X[m][ok]); rows[row][2].append(np.array([commands.index(v) for v in c[ok]]))
                rows[row][3].append(2 * si + (lab["EventPosition"].to_numpy()[m][ok] > 5))
        sub = "sub-" + Path(sd).name.split("_")[-1]
        for row, (Xs, _, ys, bs) in rows.items():
            if len(Xs) == 0:
                continue
            Xa = np.concatenate(Xs)
            f3.save(out, row, sub, Xa, Xa[:, :, :0], np.concatenate(ys), np.concatenate(bs),
                    np.round(np.arange(Xa.shape[-1]) / 200.0, 6))


if __name__ == "__main__":
    name = sys.argv[1]
    f3.TMP.mkdir(parents=True, exist_ok=True)
    if name == "ds008809":
        ds008809(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif name == "tesscco":
        tesscco(sys.argv[2], sys.argv[3])
