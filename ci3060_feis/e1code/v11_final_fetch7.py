"""Final test of v11, round 3 (docs/v11_plan.md, "R3-5 MSEEG"): fetch open EEG inside a Kaggle kernel, convert,
delete the download. Conversion only: labels are only stored as y.
All epochs: per trial mean removed, 1-40 Hz Butterworth(4) zero-phase, resampled to 200 Hz
(v11_final_fetch3.resample_to_200 = v11_final_convert.filt_resample).

  mseeg  Zenodo 10797879 (CC BY 4.0), "MSEEG: An EEG-based Dataset for Mandarin Imagined Speech BCI", 10 native
         speakers (S1-S5, S7-S11). The authors' labelled epochs "preprocessed_<state> state.zip" ->
         data-mono-sN-VowelTone-<State>-0.5-70.mat (MATLAB v7.3: eeg_data trials x 62 ch x time at 500 Hz,
         vowel_label 1-4 = a, i, u, ü; tone_label 1-4). y = vowel_label - 1 (the authors' class order); the tone
         label is not used (one label per trial set). X = the whole released epoch (its length is logged); no
         rest segment is released, so rest = the task window (label-free whitener, as for TESSCCo).
         The files hold trials sorted by class with no session or order information, so the unit is the ASU
         trial-level rule: block = fold of StratifiedKFold(10, shuffle=True, random_state=0) by vowel.
         Rows: mseeg_imagined, mseeg_intended, mseeg_spoken (the spoken row carries articulation and audio).

    python v11_final_fetch7.py mseeg OUT STATE[,STATE] [SUB ...]   (STATE imagine|intended|spoken; SUB like 1, 10)
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v11_final_fetch3 as f3  # noqa: E402

ZIPS = {"imagine": "prepocessed_imagine%20state.zip", "intended": "preprocessed_intended%20state.zip",
        "spoken": "preprocessed_spoken%20state.zip"}
ROWS = {"imagine": "mseeg_imagined", "intended": "mseeg_intended", "spoken": "mseeg_spoken"}


def mseeg(out, state, subs):
    import h5py
    from sklearn.model_selection import StratifiedKFold
    z = f3.TMP / f"mseeg_{state}.zip"
    if not z.exists():
        f3.get("https://zenodo.org/api/records/10797879/files/" + ZIPS[state] + "/content", z)
    Z = zipfile.ZipFile(z)
    names = [n for n in Z.namelist() if n.endswith(".mat")]
    print(state, len(names), "files:", names, flush=True)
    for n in names:
        s = Path(n).name.split("-")[2]                      # data-mono-sN-...
        if subs and s[1:] not in subs:
            continue
        p = Path(Z.extract(n, f3.TMP / "x"))
        with h5py.File(p) as h:
            keys = list(h.keys())
            if "eeg_data" not in keys or "vowel_label" not in keys:
                print(n, "keys", keys, ": not written", flush=True)
                p.unlink()
                continue
            X = np.asarray(h["eeg_data"], dtype=np.float32).transpose(2, 1, 0)      # trials x ch x time
            y = np.asarray(h["vowel_label"]).ravel().astype(int) - 1
        p.unlink()
        print(n, "epochs", X.shape, "s at 500 Hz:", X.shape[-1] / 500.0, "per vowel", np.bincount(y).tolist(), flush=True)
        if X.shape[0] != len(y) or y.min() < 0 or y.max() > 3:
            print(n, "trial/label mismatch: not written", flush=True)
            continue
        X = f3.resample_to_200(X, 500.0)
        fold = np.zeros(len(y), int)
        for j, (_, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
            fold[te] = j
        f3.save(out, ROWS[state], f"sub-{int(s[1:]):02d}", X, X[:, :, :0], y, fold, np.round(np.arange(X.shape[-1]) / 200.0, 6))
        del X
    Z.close()
    z.unlink()


if __name__ == "__main__":
    f3.TMP.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "mseeg":
        for st in sys.argv[3].split(","):
            mseeg(sys.argv[2], st, sys.argv[4:])
