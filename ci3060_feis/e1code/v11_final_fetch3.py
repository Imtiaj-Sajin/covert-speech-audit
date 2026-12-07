"""Final test of v11, round 3 (docs/v11_plan.md, "Final test, round 3"): fetch open EEG inside a Kaggle kernel,
one recording at a time, epoch it and delete the raw file. Conversion only: labels are only stored as y.
All epochs: per trial mean removed, 1-40 Hz Butterworth(4) zero-phase, resampled to 200 Hz
(v11_final_convert.filt_resample, as Coretto/ASU/ds006104).

  rekrut   Zenodo 15516012 (CC BY 4.0), participant_N.fif, 64-ch EEG at 500 Hz. Event codes 11-15 overt and
           21-25 imagined (Up, Left, Right, Pick, Push); 5 = space bar; 3 = EndOfLevel. Each class event is
           located against the preceding space-bar press: the fixation cross (speech onset cue) is 2 s after the
           press. If the median press-to-event lag is 1.5-2.5 s the class event marks the cross; if it is
           below 0.5 s it marks the press and the cross is taken at event + 2 s; otherwise the participant is
           not written. Level = number of EndOfLevel events before the trial; levels with fewer than 20 trials
           of the condition are dropped (tutorial, partial). X = 0-2 s after the cross, rest = -3..-2 s (the
           second before the press), y = code - 11 or code - 21, block = level.
           Rows: rekrut_overt, rekrut_imagined.
  cpseed   OpenNeuro ds006465 (CC0). One events.tsv row per trial (onset in s; trial_type = syllable 1-10;
           the "sample" column is ignored). Phase windows relative to the trial onset are the constants
           PHASES below (fixed before any decoding, from the published paradigm and the alignment of the
           authors' preprocessed epochs to the raw recording, label-free). Sessions = blocks; participants with
           fewer than 3 sessions are not written. Sampling rate and channels are read from each EDF (the
           JSON sidecars are templated); EEG channels only ("Status" dropped).
           Rows: cpseed_overt, cpseed_mouthed, cpseed_imagined.

    python v11_final_fetch3.py rekrut|cpseed OUT SUB [SUB ...]
"""
import csv
import io
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from v11_final_convert import filt_resample  # noqa: E402

TMP = Path(os.environ.get("FETCH_TMP", "/tmp/fetch3"))
PHASES = {}          # cpseed: {row: (t0, t1)} relative to the trial onset; set in the plan before any run


def get(url, dst=None):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                if dst is None:
                    return r.read()
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                with open(dst, "wb") as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                return Path(dst)
        except Exception as e:                                          # network retry only
            print("  retry", url, e, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def resample_to_200(X, fs):
    from fractions import Fraction
    fr = Fraction(200, int(round(fs))).limit_denominator(1000)
    return filt_resample(X, fs, fr.numerator, fr.denominator)


def save(out, row, sub, X, rest, y, block, times, **extra):
    d = Path(out) / row
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{sub}.npz", X=X, rest=rest, y=np.asarray(y), block=np.asarray(block), times=times, **extra)
    print(row, sub, X.shape, "blocks", len(np.unique(block)), "per class", np.bincount(y).tolist(), flush=True)


def rekrut(out, subs):
    import mne
    mne.set_log_level("ERROR")
    ev_id = {"space_bar": 5, "EndOfLevel": 3, **{f"Overt_{w}": 11 + i for i, w in enumerate(["Up", "Left", "Right", "Pick", "Push"])},
             **{f"Silent_{w}": 21 + i for i, w in enumerate(["Up", "Left", "Right", "Pick", "Push"])}}
    for p in subs:
        f = get(f"https://zenodo.org/api/records/15516012/files/participant_{p}.fif/content", TMP / f"p{p}.fif")
        raw = mne.io.read_raw_fif(f, preload=True)
        if raw.info.get("events"):                                      # events stored in the fif info (Rekrut files)
            ev = np.concatenate([np.asarray(e["list"], dtype=np.int64).reshape(-1, 3) for e in raw.info["events"]])
            if ev[:, 0].min() >= raw.first_samp and ev[:, 0].max() < raw.first_samp + raw.n_times:
                ev[:, 0] -= raw.first_samp
            ev = ev[np.argsort(ev[:, 0], kind="stable")]
            print(f"participant_{p}: {len(ev)} info events, codes", dict(zip(*np.unique(ev[:, 2], return_counts=True))), flush=True)
        elif len(raw.annotations):
            names = set(raw.annotations.description)
            mapping = {d: ev_id[d] for d in names if d in ev_id}
            mapping.update({d: int(d) for d in names if d.strip().isdigit()})
            ev, _ = mne.events_from_annotations(raw, event_id=mapping)
        else:
            ev = mne.find_events(raw, shortest_event=1)
        raw.pick("eeg")
        fs = raw.info["sfreq"]
        data = raw.get_data() * 1e6
        del raw
        f.unlink()
        t = (ev[:, 0] - 0) / fs
        code = ev[:, 2]
        press = t[code == 5]
        cls = np.flatnonzero(((code >= 11) & (code <= 15)) | ((code >= 21) & (code <= 25)))
        lag = np.array([t[i] - press[press <= t[i]].max() if np.any(press <= t[i]) else np.nan for i in cls])
        med = np.nanmedian(lag)
        if 1.5 <= med <= 2.5:
            cross = t[cls]
        elif med < 0.5:
            cross = t[cls] + 2.0
        else:
            print(f"participant_{p}: median press-to-event lag {med:.3f} s: not written", flush=True)
            continue
        level = np.array([np.sum((code == 3) & (t < t[i])) for i in cls])
        i0 = int(round(-3.5 * fs)); n = int(round(6.0 * fs))
        sub = f"sub-{int(p):02d}"
        for row, lo in [("rekrut_overt", 11), ("rekrut_imagined", 21)]:
            sel = np.flatnonzero((code[cls] >= lo) & (code[cls] <= lo + 4))
            lv, cnt = np.unique(level[sel], return_counts=True)
            sel = sel[np.isin(level[sel], lv[cnt >= 20])]
            o = np.round(cross[sel] * fs).astype(int)
            ok = (o + i0 >= 0) & (o + i0 + n <= data.shape[1])
            sel, o = sel[ok], o[ok]
            X = resample_to_200(np.stack([data[:, k + i0:k + i0 + n] for k in o]), fs)
            tt = -3.5 + np.arange(X.shape[-1]) / 200.0
            w = (tt >= -1e-9) & (tt < 2.0 - 1e-9)
            r = (tt >= -3.0 - 1e-9) & (tt < -2.0 - 1e-9)
            save(out, row, sub, X[..., w], X[..., r], code[cls][sel] - lo, level[sel], tt[w], lag=lag[sel])
        del data


def cpseed(out, subs):
    import mne
    mne.set_log_level("ERROR")
    S3 = "https://s3.amazonaws.com/openneuro.org/ds006465"
    lo = min(t0 for t0, _ in PHASES.values()); hi = max(t1 for _, t1 in PHASES.values())
    for sub in subs:
        acc = {row: ([], [], [], []) for row in PHASES}
        sessions = []
        for ss in range(1, 5):
            b = f"{S3}/{sub}/ses-{ss}/eeg/{sub}_ses-{ss}_task-imaginedspeech"
            try:
                ev = list(csv.DictReader(io.StringIO(get(b + "_events.tsv").decode()), delimiter="\t"))
            except RuntimeError:
                continue
            f = get(b + "_eeg.edf", TMP / f"{sub}_{ss}.edf")
            raw = mne.io.read_raw_edf(f, preload=True)
            raw.drop_channels([c for c in raw.ch_names if c.lower() in ("status", "trigger", "markers")])
            fs = raw.info["sfreq"]
            data = raw.get_data() * 1e6
            del raw
            f.unlink()
            sessions.append(ss)
            on = np.array([float(e["onset"]) for e in ev]); y = np.array([int(float(e["trial_type"])) - 1 for e in ev])
            i0, n = int(round((lo - 1.0) * fs)), int(round((hi - lo + 1.0) * fs))
            o = np.round(on * fs).astype(int)
            ok = (o + i0 >= 0) & (o + i0 + n <= data.shape[1])
            X = resample_to_200(np.stack([data[:, k + i0:k + i0 + n] for k in o[ok]]), fs)
            tt = (lo - 1.0) + np.arange(X.shape[-1]) / 200.0
            r = (tt >= lo - 1.0 - 1e-9) & (tt < lo - 1e-9)
            for row, (t0, t1) in PHASES.items():
                w = (tt >= t0 - 1e-9) & (tt < t1 - 1e-9)
                acc[row][0].append(X[..., w]); acc[row][1].append(X[..., r]); acc[row][2].append(y[ok])
                acc[row][3].append(np.full(ok.sum(), ss))
            del data
        if len(sessions) < 3:
            print(sub, "sessions", sessions, "< 3: not written", flush=True)
            continue
        for row in PHASES:
            Xs, Rs, ys, bs = acc[row]
            save(out, row, sub, np.concatenate(Xs), np.concatenate(Rs), np.concatenate(ys), np.concatenate(bs),
                 np.round(PHASES[row][0] + np.arange(Xs[0].shape[-1]) / 200.0, 6))


if __name__ == "__main__":
    name, out, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    TMP.mkdir(parents=True, exist_ok=True)
    {"rekrut": rekrut, "cpseed": cpseed}[name](out, subs)
