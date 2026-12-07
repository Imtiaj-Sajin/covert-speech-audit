"""Final test of v11 (docs/v11_plan.md, "Final test"): convert the unseen datasets into the epochs npz that
forward_v6.load reads (X, y, block, times, and `rest` where a separate rest window exists). Conversion only:
no label is used in any step (Coretto's and ASU's fold assignment uses block ids or the class counts only through
StratifiedKFold, which never sees the signals).

    python v11_final_convert.py DATASET SRC DST
    DATASET: areeg | bcic | coretto | asu
"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.model_selection import GroupKFold, StratifiedKFold

FS = 200


def filt_resample(X, fs_in, up, down):
    """per trial: mean removed, 1-40 Hz 4th-order Butterworth zero-phase, polyphase resampling to 200 Hz."""
    X = X.astype(np.float64)
    X = X - X.mean(-1, keepdims=True)
    X = sosfiltfilt(butter(4, [1, 40], "bandpass", fs=fs_in, output="sos"), X, axis=-1)
    return np.float32(resample_poly(X, up, down, axis=-1))


def areeg(src, dst):
    for f in sorted(glob.glob(f"{src}/**/sub-*.npz", recursive=True)):
        d = np.load(f)
        np.savez(Path(dst) / Path(f).name, X=d["X"], rest=d["X_rest"], y=d["y"], block=d["block"], times=d["times"])


def bcic(src, dst):
    for f in sorted(glob.glob(f"{src}/**/audit/sub-*.npz", recursive=True)):
        d = np.load(f)
        np.savez(Path(dst) / Path(f).name, X=d["X"], y=d["y"], block=d["block"], times=d["times"])


def coretto(src, dst):
    for f in sorted(glob.glob(f"{src}/**/raw_S*.npz", recursive=True)):
        d = np.load(f)
        X = filt_resample(d["X"], 1024, 25, 128)                       # 4096 -> 800 samples
        fold = np.zeros(len(d["y"]), int)
        for k, (_, te) in enumerate(GroupKFold(3).split(X, groups=d["block"])):
            fold[te] = k
        name = "sub-" + Path(f).stem.split("_S")[1] + ".npz"
        np.savez(Path(dst) / name, X=X, y=d["y"].astype(int), block=fold, vowel_block=d["block"], art=d["art"],
                 times=np.arange(X.shape[-1]) / FS)


def asu(src, dst):
    for f in sorted(glob.glob(f"{src}/**/*_sub-*.npz", recursive=True)):
        group, sub = Path(f).stem.split("_")
        d = np.load(f)
        y = d["y"].astype(int)
        y = y - y.min()
        X = filt_resample(d["X"], 256, 25, 32)                         # 1280 -> 1000 samples
        fold = np.zeros(len(y), int)
        for k, (_, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
            fold[te] = k
        out = Path(dst) / group
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"{sub}.npz", X=X, y=y, block=fold, times=np.arange(X.shape[-1]) / FS)


if __name__ == "__main__":
    name, src, dst = sys.argv[1:4]
    Path(dst).mkdir(parents=True, exist_ok=True)
    {"areeg": areeg, "bcic": bcic, "coretto": coretto, "asu": asu}[name](src, dst)
    print("converted", name, len(glob.glob(f"{dst}/**/*.npz", recursive=True)), "files", flush=True)
