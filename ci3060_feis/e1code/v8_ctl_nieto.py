"""Rest-window and previous-trial controls for FROZEN_V8 (docs/infomax_plan.md, 6 Dec). v8.py is not changed.

The window is cut out of each epoch BEFORE v8 sees the data, so that no filter can carry post-cue signal into the
pre-cue window.

    task_short  [1.5, 1.95] s, current label (length-matched to rest)
    rest        [-0.5, -0.05] s, current label
    previous    [1.5, 3.5] s, label of the previous trial of the same session; first trial of each session dropped
    current_sub [1.5, 3.5] s, current label on the same trials as `previous`

    python -W ignore code/v8_ctl_nieto.py E:/ci_data/nieto_deriv/pronounced nieto_pronounced E:/tmp/v8ctl results/forward/v8_ctl
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import v8

CONTROLS = {"task_short": (1.5, 1.95, False), "rest": (-0.5, -0.05, False),
            "previous": (1.5, 3.5, True), "current_sub": (1.5, 3.5, True)}


def cut(src, dst, name):
    if dst.exists():
        return
    t0, t1, drop_first = CONTROLS[name]
    d = np.load(src, allow_pickle=True)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    m = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
    keep = np.ones(len(y), bool)
    if drop_first:
        keep = np.r_[False, block[1:] == block[:-1]]
        if name == "previous":
            y = np.r_[y[:1], y[:-1]]
    np.savez(dst, X=X[keep][..., m], y=y[keep], block=block[keep], times=times[m], rest=d["rest"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("task"); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (t0, t1, _) in CONTROLS.items():
        work = Path(a.work) / f"{a.task}_{name}"
        work.mkdir(parents=True, exist_ok=True)
        files = []
        for f in sorted(glob.glob(os.path.join(a.epochs, "*.npz"))):
            dst = work / Path(f).name
            cut(f, dst, name)
            files.append(str(dst))
        tag = f"{a.task}_{name}"
        print("==", tag, flush=True)
        Parallel(n_jobs=a.jobs)(delayed(v8.run)(f, t0, t1, "separate", a.out, tag, 10**9) for f in files)
        v8.summarise(a.out, tag)
    print("CONTROLS_DONE", a.task, flush=True)


if __name__ == "__main__":
    main()
