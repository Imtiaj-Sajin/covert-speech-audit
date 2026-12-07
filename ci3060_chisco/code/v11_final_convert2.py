"""Final test of v11, round 2 (docs/v11_plan.md, "Final test, round 2"): conversion only, into the epochs npz that
forward_v6.load reads. No label is used in any step.

  chisco   E:/ci_data/chisco_deriv/chisco (prepare_chisco.py: 1-40 Hz, 100 Hz, epochs -1..8.3 s from reading onset,
           float16, block = recording day, y = 39 semantic categories). Only the trials of the participant's 5
           most frequent semantic categories are kept (counts only; ties to the lower category id); y = 0..4 in
           category-id order. Written: X = imagined-speech window 5.0-8.3 s (330 samples, float16 as stored),
           rest = -1.0-0.0 s (end of the preceding rest, 100 samples), y, category, block (day), times.
           Amendment (after a crash before any accuracy: v8's 55-95 Hz band needs sfreq > 190 Hz): the whole stored
           epoch is upsampled 100 -> 200 Hz (scipy resample_poly 2/1, float32) before the windows are cut, so X has
           660 samples and rest 200; 200 Hz is the rate of every other final-test dataset.
  ds007591 E:/ci_data/audit_deriv/ds007591_<cond> (convert_ds007591.py). block = half-recording: trials of each
           recording in stored (event) order, first half -> 2*rec, second half -> 2*rec+1 (first half gets the
           extra trial when odd). X and X_rest (-> rest) unchanged.

    python v11_final_convert2.py chisco|ds007591 SRC DST
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def chisco(src, dst):
    for f in sorted(glob.glob(f"{src}/sub-*.npz")):
        d = np.load(f)
        t0 = d["times"]
        y = d["y"]
        c = np.bincount(y)
        top = np.sort(np.lexsort((np.arange(len(c)), -c))[:5])      # 5 most frequent categories, ties: lower id
        keep = np.flatnonzero(np.isin(y, top))
        Xs = d["X"][keep]
        X = np.concatenate([resample_poly(Xs[i:i + 200].astype(np.float32), 2, 1, axis=-1)
                            for i in range(0, len(keep), 200)])
        t = t0[0] + np.arange(X.shape[-1]) / 200.0
        w = (t >= 5.0 - 1e-9) & (t < 8.3 - 1e-9)
        r = (t >= -1.0 - 1e-9) & (t < 0.0 - 1e-9)
        np.savez(Path(dst) / Path(f).name, X=X[..., w].astype(np.float16), rest=X[..., r].astype(np.float32),
                 y=np.searchsorted(top, y[keep]), category=y[keep], block=d["block"][keep], times=t[w])
        print(Path(f).name, X[..., w].shape, "categories", top.tolist(), flush=True)


def ds007591(src, dst):
    for f in sorted(glob.glob(f"{src}/sub-*.npz")):
        d = np.load(f)
        rec = d["block"]
        half = np.zeros(len(rec), int)
        for k, b in enumerate(np.unique(rec)):
            idx = np.flatnonzero(rec == b)
            n1 = (len(idx) + 1) // 2
            half[idx[:n1]] = 2 * k
            half[idx[n1:]] = 2 * k + 1
        np.savez(Path(dst) / Path(f).name, X=d["X"], rest=d["X_rest"], y=d["y"], block=half, recording=rec,
                 times=d["times"])


if __name__ == "__main__":
    name, src, dst = sys.argv[1:4]
    Path(dst).mkdir(parents=True, exist_ok=True)
    {"chisco": chisco, "ds007591": ds007591}[name](src, dst)
    print("converted", name, len(glob.glob(f"{dst}/*.npz")), "files", flush=True)
