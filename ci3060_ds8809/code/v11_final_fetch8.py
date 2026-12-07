"""Final test of v11, round 3 (docs/v11_plan.md, "R3-9 Matin"): fetch open EEG inside a Kaggle kernel, epoch it
and delete the raw file. Conversion only: labels are only stored as y.
All epochs: per trial mean removed, 1-40 Hz Butterworth(4) zero-phase, resampled to 200 Hz
(v11_final_fetch3.resample_to_200 = v11_final_convert.filt_resample).

  matin  Mendeley Data v3tbnxpgm8 (CC BY 4.0), "Imagined Speech eeg data", 9 participants (001-009), 64-ch EEG at
         250 Hz, two words (Off, On; y in sorted order). One EDF and one CSV per block. Block files are paired by
         a normalised stem ('-' -> '_', 'Cue' -> 'WQ'): <sub>_NQ_B<k>[ _<j>] = no-cue blocks, <sub>_WQ_B<k> = cued
         blocks (sound, visual or both). Each block's EDF "Trigger" channel has one onset (code 48) per CSV row;
         trial i of the block gets the CSV row i word. A block whose onset count differs from its CSV row count
         is not used (logged); so is a block whose EDF cannot be read (A5). X = 0-2.5 s after the onset (the authors' 2.5 s segments); rest = -0.5..0 s before
         it (the shortest onset-to-onset gap in the metadata probe was 3.3 s, so it never overlaps the previous
         trial's window). EEG channels only (Trigger, KEY, MOUSE dropped). Unit = block (leave-block-out);
         rows with fewer than 3 usable blocks are not written.
         Rows: matin_nocue, matin_cued (the cued row's window contains the word cue itself: sound/visual
         stimulus, so it is a perception-plus-imagery row).

    python v11_final_fetch8.py matin OUT SUB [SUB ...]     (SUB like 001)
"""
import collections
import csv
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v11_final_fetch3 as f3  # noqa: E402

WORDS = ["Off", "On"]


def get(url, dst=None):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-client"})
            with urllib.request.urlopen(req, timeout=600) as r:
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


def norm(name):
    return re.sub(r"\.(edf|csv)$", "", name).replace("-", "_").replace("_Cue_", "_WQ_")


def matin(out, subs):
    import mne
    mne.set_log_level("ERROR")
    d = json.loads(get("https://data.mendeley.com/public-api/datasets/v3tbnxpgm8"))
    U = {f["filename"]: (f.get("content_details") or {}).get("download_url") for f in d.get("files") or []}
    for s in subs:
        blocks = collections.defaultdict(dict)
        for n in U:
            if n.startswith(s) and n.endswith((".edf", ".csv")):
                blocks[norm(n)][n[-3:]] = n
        rows = {"matin_nocue": ([], [], [], []), "matin_cued": ([], [], [], [])}
        for bi, (stem, pair) in enumerate(sorted(blocks.items())):
            kind = "matin_nocue" if "_NQ_" in stem else "matin_cued" if "_WQ_" in stem else None
            if kind is None or set(pair) != {"edf", "csv"}:
                print(stem, "unpaired or unknown block:", pair, flush=True)
                continue
            lines = [l for l in get(U[pair["csv"]]).decode("utf-8", "replace").splitlines() if l.strip()]
            words = [r["Word"].strip() for r in csv.DictReader(io.StringIO("\n".join(lines)))]
            p = get(U[pair["edf"]], f3.TMP / "m.edf")
            try:                                                 # A5: unreadable EDF header -> block not used
                raw = mne.io.read_raw_edf(str(p), preload=True)
            except Exception as ex:                                     # noqa: BLE001
                print(stem, "EDF unreadable:", type(ex).__name__, str(ex)[:100], ": block not used", flush=True)
                p.unlink()
                continue
            p.unlink()
            fs = raw.info["sfreq"]
            ev = mne.find_events(raw, stim_channel="Trigger", shortest_event=1)
            ev = ev[ev[:, 2] == 48]
            if len(ev) != len(words) or not set(words) <= set(WORDS):
                print(stem, "onsets", len(ev), "csv rows", len(words), "words", sorted(set(words)), ": block not used", flush=True)
                continue
            eeg = raw.copy().pick([c for c in raw.ch_names if c not in ("Trigger", "KEY", "MOUSE")]).get_data() * 1e6
            del raw
            n_x, n_r = int(round(2.5 * fs)), int(round(0.5 * fs))
            ok = (ev[:, 0] - n_r >= 0) & (ev[:, 0] + n_x <= eeg.shape[1])
            X = np.stack([eeg[:, i:i + n_x] for i in ev[ok, 0]]).astype(np.float32)
            R = np.stack([eeg[:, i - n_r:i] for i in ev[ok, 0]]).astype(np.float32)
            y = np.array([WORDS.index(w) for w, k in zip(words, ok) if k])
            print(s, stem, kind, "trials", len(y), "of", len(words), "fs", fs, "ch", eeg.shape[0], flush=True)
            del eeg
            acc = rows[kind]
            acc[0].append(f3.resample_to_200(X, fs)); acc[1].append(f3.resample_to_200(R, fs))
            acc[2].append(y); acc[3].append(np.full(len(y), bi))
        for row, (Xs, Rs, ys, bs) in rows.items():
            if len(Xs) < 3:
                print(s, row, "blocks", len(Xs), "< 3: not written", flush=True)
                continue
            Xa = np.concatenate(Xs)
            f3.save(out, row, f"sub-{s}", Xa, np.concatenate(Rs), np.concatenate(ys), np.concatenate(bs),
                    np.round(np.arange(Xa.shape[-1]) / 200.0, 6))


if __name__ == "__main__":
    f3.TMP.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "matin":
        matin(sys.argv[2], sys.argv[3:])
