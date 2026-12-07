"""Final test of v11 (docs/v11_plan.md, "Final test, round 2", items A and B): fetch public OpenNeuro EEG straight
from the OpenNeuro S3 bucket inside a Kaggle kernel, one recording at a time, epoch it and delete the raw file.
Conversion only: no label is used in any step except to store y.

  chisco   ds005170 (CC0). Same processing as code/prepare_chisco.py (imported constants; 1-40 Hz zero-phase,
           100 Hz, epochs -1..8.3 s from the "100" reading-onset annotation, labels from json/textmaps.json and
           textdataset/split_data_N.xlsx, block = recording day), done run by run with the EDF deleted after use.
           Output has prepare_chisco.py's format; code/v11_final_convert2.py (top-5 rule, 200 Hz) is applied after.
  ds006104 (CC0) task "singlephoneme" (participants S01-S16; listening to 11 single phonemes in noise, TMS pulse pair
           70-430 ms before each stimulus). Epochs are locked to the trial's TMS pulse (the TMS-to-stimulus lag
           depends on the phoneme, so stimulus-locked epochs would carry the TMS artifact at a class-dependent
           time; TMS-locked, the artifact is identical for every class). Per trial: 61 EEG channels (channels.tsv
           type EEG), -1.0..1.5 s from TMS at 2000 Hz, mean removed, 1-40 Hz Butterworth(4) zero-phase, 200 Hz
           (v11_final_convert.filt_resample). X = 0.15-0.65 s after TMS, rest = -0.6..-0.1 s before TMS,
           y = phoneme in sorted order (a b d e i o p s t u z), block = consecutive block of 55 stimulus trials
           (one TMS-target block). Participants with fewer than 3 blocks are not written.

    python v11_final_fetch.py chisco|ds006104 OUT SUB [SUB ...]
"""
import csv
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

S3 = "https://s3.amazonaws.com/openneuro.org"
TMP = Path(os.environ.get("FETCH_TMP", "/tmp/fetch"))


def keys(prefix):
    out, token = [], None
    while True:
        url = f"{S3}?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        t = urllib.request.urlopen(url, timeout=120).read().decode()
        out += re.findall(r"<Key>(.*?)</Key>", t)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return out
        token = m.group(1)


def get(key, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{S3}/{key}", timeout=300) as r, open(dst, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            return dst
        except Exception as e:                                          # network retry only
            print("  retry", key, e, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"download failed: {key}")


def chisco(out, subs):
    import mne
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).parent))
    from prepare_chisco import DROP, EOG, SF, T0, T1, run_number
    mne.set_log_level("ERROR")
    root = TMP / "ds005170"
    textmap = json.load(open(get("ds005170/json/textmaps.json", root / "json/textmaps.json"), encoding="utf-8"))
    for sub in subs:
        edfs = sorted((k for k in keys(f"ds005170/{sub}/") if k.endswith("_eeg.edf")), key=lambda k: run_number(Path(k)))
        X, E, y, session, run_id, ch = [], [], [], [], [], None
        for k in edfs:
            r = run_number(Path(k))
            xl = root / f"textdataset/split_data_{r}.xlsx"
            if not xl.exists():
                get(f"ds005170/textdataset/split_data_{r}.xlsx", xl)
            sent = pd.read_excel(xl).iloc[:, 0].astype(str).str.strip()
            f = get(k, TMP / Path(k).name)
            raw = mne.io.read_raw_edf(f, preload=True)
            on = raw.annotations.onset[raw.annotations.description == "100"]
            if len(on) != len(sent):
                print(f"  run {r}: {len(on)} events but {len(sent)} sentences, skipped", flush=True)
                f.unlink()
                continue
            raw.filter(1.0, 40.0, phase="zero", picks="all")
            raw.resample(SF)
            eeg = raw.copy().drop_channels(EOG + DROP).get_data()
            eog = raw.copy().pick(EOG).get_data()
            ch = [c for c in raw.ch_names if c not in EOG + DROP]
            i0, n = int(round(T0 * SF)), int(round((T1 - T0) * SF))
            for o, s in zip(np.round(on * SF).astype(int), sent):
                if s not in textmap or o + i0 < 0 or o + i0 + n > eeg.shape[1]:
                    continue
                X.append(eeg[:, o + i0:o + i0 + n].astype(np.float16)); E.append(eog[:, o + i0:o + i0 + n].astype(np.float16))
                y.append(int(textmap[s])); session.append(int(Path(k).parts[-3].split("-")[1])); run_id.append(r)
            del raw, eeg, eog
            f.unlink()                                                  # raw EDF deleted after use
            print(f"  {sub} run {r}: {len(sent)} trials", flush=True)
        X = np.stack(X)
        common = dict(y=np.array(y), block=np.array(session), run=np.array(run_id), times=T0 + np.arange(X.shape[-1]) / SF)
        Path(out).mkdir(parents=True, exist_ok=True)
        np.savez(Path(out) / f"{sub}.npz", X=X, ch_names=np.array(ch), **common)
        print(sub, X.shape, "classes", len(np.unique(y)), "sessions", np.unique(session).tolist(), flush=True)


PHON = ["a", "b", "d", "e", "i", "o", "p", "s", "t", "u", "z"]


def ds006104(out, subs):
    import mne
    sys.path.insert(0, str(Path(__file__).parent))
    from v11_final_convert import filt_resample
    mne.set_log_level("ERROR")
    for sub in subs:
        b = f"ds006104/sub-{sub}/ses-02/eeg/sub-{sub}_ses-02_task-singlephoneme"
        ev = list(csv.DictReader(open(get(b + "_events.tsv", TMP / f"{sub}_events.tsv")), delimiter="\t"))
        chs = list(csv.DictReader(open(get(b + "_channels.tsv", TMP / f"{sub}_channels.tsv")), delimiter="\t"))
        eegch = [c["name"] for c in chs if c["type"].upper() == "EEG"]
        tms, trials = None, []
        for e in ev:
            if e["trial_type"] == "TMS":
                tms = float(e["onset"])
            elif e["trial_type"] == "stimulus":
                trials.append((tms, float(e["onset"]), e["phoneme1"].strip()))
                tms = None
        nblk = len(trials) // 55
        if nblk < 3:
            print(sub, "blocks", nblk, "< 3: not written", flush=True)
            continue
        f = get(b + "_eeg.edf", TMP / f"{sub}.edf")
        raw = mne.io.read_raw_edf(f, preload=True, include=eegch)
        fs = raw.info["sfreq"]
        assert fs == 2000.0, fs
        data = raw.get_data(picks=eegch) * 1e6                          # uV
        del raw
        f.unlink()                                                      # raw EDF deleted after use
        i0, n = int(round(-1.0 * fs)), int(round(2.5 * fs))
        X, y, blk, lag = [], [], [], []
        for i, (t, s, p) in enumerate(trials):
            if t is None or p not in PHON or i // 55 >= nblk:
                continue
            o = int(round(t * fs))
            if o + i0 < 0 or o + i0 + n > data.shape[1]:
                continue
            X.append(data[:, o + i0:o + i0 + n]); y.append(PHON.index(p)); blk.append(i // 55); lag.append(s - t)
        del data
        X = filt_resample(np.stack(X), 2000, 1, 10)                     # 5000 -> 500 samples, -1.0..1.5 s
        t = -1.0 + np.arange(X.shape[-1]) / 200.0
        w = (t >= 0.15 - 1e-9) & (t < 0.65 - 1e-9)
        r = (t >= -0.6 - 1e-9) & (t < -0.1 - 1e-9)
        Path(out).mkdir(parents=True, exist_ok=True)
        np.savez(Path(out) / f"sub-{sub}.npz", X=X[..., w], rest=X[..., r], y=np.array(y), block=np.array(blk),
                 lag=np.array(lag), times=t[w], ch_names=np.array(eegch))
        print(f"sub-{sub}", X[..., w].shape, "blocks", nblk, "per class", np.bincount(y).tolist(), flush=True)


if __name__ == "__main__":
    name, out, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    TMP.mkdir(parents=True, exist_ok=True)
    {"chisco": chisco, "ds006104": ds006104}[name](out, subs)
