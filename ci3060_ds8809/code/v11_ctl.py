"""Covert-speech controls for frozen v11 (docs/v11_plan.md, "v11 covert controls"), identical to the controls run
for v8 (code/v8_ctl_nieto.py, code/v8_ctl_meg.py; paper section on controls). Wrapper only: each window is cut out
of the epoch before any filtering (v8_ctl_nieto.cut, unchanged), then for each participant the final-test wrapper
step v11_final_run.one runs v8 (frozen), the 8 baselines on the same blocks and v11 (a_pool). No decoder change.

  nieto_inner  task_short 1.5-1.95 s | rest -0.5..-0.05 s | previous 1.5-3.5 s, previous trial's label
               (same session, first trial dropped) | current_sub 1.5-3.5 s, current label on the same trials
  meg_silent   cut 4.0-5.5 s (ends 0.5 s before the overt cue) | rest -0.5..-0.05 s | previous 4-6 s |
               current_sub 4-6 s

    python v11_ctl.py EPOCHS nieto_inner|meg_silent WORK OUT [--only sub-..] [--controls name ..]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v11_final_run as fr                                   # sets the BLAS threads to 1 before numpy
import pandas as pd

import v11
import v8_ctl_nieto as base

CONTROLS = {
    "nieto_inner": {"task_short": (1.5, 1.95, False), "rest": (-0.5, -0.05, False),
                    "previous": (1.5, 3.5, True), "current_sub": (1.5, 3.5, True)},
    "meg_silent": {"cut": (4.0, 5.5, False), "rest": (-0.5, -0.05, False),
                   "previous": (4.0, 6.0, True), "current_sub": (4.0, 6.0, True)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("task", choices=list(CONTROLS)); ap.add_argument("work")
    ap.add_argument("out"); ap.add_argument("--only", nargs="*"); ap.add_argument("--controls", nargs="*")
    a = ap.parse_args()
    ctl = CONTROLS[a.task]
    base.CONTROLS.clear()
    base.CONTROLS.update(ctl)
    for name, (t0, t1, _) in ctl.items():
        if a.controls and name not in a.controls:
            continue
        tag = f"{a.task}_{name}"
        work, out = Path(a.work) / tag, Path(a.out) / tag
        work.mkdir(parents=True, exist_ok=True)
        (out / fr.V8DIR).mkdir(parents=True, exist_ok=True)
        (out / "v11").mkdir(parents=True, exist_ok=True)
        if not (out / "v8_scoreboard.csv").exists():
            pd.DataFrame(columns=["task", "participant", "best_baseline"]).to_csv(out / "v8_scoreboard.csv", index=False)
        files = sorted(glob.glob(os.path.join(a.epochs, "sub-*.npz")))
        if a.only:
            files = [f for f in files if Path(f).stem in a.only]
        v11.TASKS[tag] = (str(work), (t0, t1), "separate", fr.V8DIR)
        print("==", tag, flush=True)
        rows = []
        for f in files:                                       # one participant at a time: cut, run, delete the cut
            dst = work / Path(f).name
            base.cut(f, dst, name)
            rows.append(fr.one(tag, str(dst), out, t0, t1, "separate"))
            dst.unlink()
        pd.DataFrame(rows).to_csv(out / (f"rows_{tag}" + ("_" + a.only[0] if a.only else "") + ".csv"), index=False)
    print("CONTROLS_DONE", a.task, flush=True)


if __name__ == "__main__":
    main()
