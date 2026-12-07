"""Review round E1 (docs/v11_plan.md, "Review round", E1): planted codes decoded by the frozen pooled decoder.

For one dataset and one (code, amplitude), each participant's epochs get a class-specific code added to the
decoding window, using the frozen code/sensitivity_audit.py (plant and its KINDS: evoked, evoked_jitter and power;
50% trial-wise amplitude variation; jitter as there; class-specific random spatial pattern; seed = participant
index as there). Amplitude alpha is a fraction of the in-band background (sensitivity_audit.plant: the median
single-trial SD of the window after band-passing to the code's band). The planted epochs are written to a work
folder and run through v8.run and then v11.run (both unchanged; the same calls and arguments as
code/v11_final_run.one), without the 8 benchmark baselines: v11.run reads only v8's npz and fits its 4 baseline
experts itself, so the 8 are not an input (decision of the review round, to save compute). Only the window of X is
changed, and the rest segments are left as they are.

Reference column: the published sensitivity analysis itself (sensitivity_audit.one: shrinkage LDA with the code's
own features, leave-one-block-out, permutation null), at all five amplitudes, on the same planted data
(same seed, so the same code).

Per participant it also records the planted amplitude in data units (alpha x scale) and the reference amplitude
of the participant's own overt or perceived response, in the same file or a paired folder:
  evoked codes: RMS over channels and time of the trial-averaged response, band-passed 2-8 Hz, in the reference
                window
  power code:   the median single-trial SD after band-passing 13-30 Hz in the reference window
The fraction is alpha x scale / reference.

    python code/review_e1_planted.py NAME EPOCHS WORK OUT --window t0:t1 --rest R --kind K --alpha A
           [--ref-dir DIR] --ref-window t0:t1 [--only sub-..] [--lda-only]
"""
import argparse
import glob
import os
import sys
import time
import traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score

import folds
import sensitivity_audit as sa
import v8
import v11
import v11_final_run as fr

ALPHAS = [0.02, 0.05, 0.10, 0.20, 0.30]


def ref_amplitude(path, win, kind):
    d = folds.load(Path(path))
    t = d["times"]; sf = 1.0 / np.median(np.diff(t))
    band = sa.KINDS[kind][0]
    sos = butter(4, band, btype="band", fs=sf, output="sos")
    sel = (t >= win[0] - 1e-9) & (t < win[1] - 1e-9)
    Xb = sosfiltfilt(sos, d["X"][..., sel].astype(np.float64), axis=-1)
    if kind == "power":
        return float(np.median(Xb.std(axis=(1, 2))))
    return float(np.sqrt(np.mean(Xb.mean(0) ** 2)))


def scale_of(X, times, win, sf, kind):  # as in sensitivity_audit.plant
    sos = butter(4, sa.KINDS[kind][0], btype="band", fs=sf, output="sos")
    sel = np.flatnonzero((times >= win[0] - 1e-9) & (times < win[1] - 1e-9))
    return float(np.median(sosfiltfilt(sos, X[..., sel].astype(np.float64), axis=-1).std(axis=(1, 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("epochs"); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--kind", required=True, choices=list(sa.KINDS)); ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--ref-dir"); ap.add_argument("--ref-window", required=True)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--lda-only", action="store_true")
    ap.add_argument("--seed-from-id", action="store_true",
                    help="seed = (number in sub-NN) - 1, the sorted index over the full participant set, for runs whose "
                         "epochs folder holds only some participants (Chisco kernels); default off = file index")
    a = ap.parse_args()
    if a.alpha not in ALPHAS:
        raise SystemExit(f"alpha must be one of {ALPHAS}")
    t0, t1 = (float(v) for v in a.window.split(":"))
    r0, r1 = (float(v) for v in a.ref_window.split(":"))
    tag = f"{a.name}_{a.kind}_a{int(round(100 * a.alpha)):02d}"
    files = sorted(glob.glob(os.path.join(a.epochs, "sub-*.npz")))
    seeds = {Path(f).stem: i for i, f in enumerate(files)}           # sensitivity_audit: seed = file index
    if a.seed_from_id:
        seeds = {Path(f).stem: int("".join(ch for ch in Path(f).stem if ch.isdigit())) - 1 for f in files}
    if a.only:
        files = [f for f in files if Path(f).stem in a.only]
    work = Path(a.work) / tag; work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) / tag
    (out / fr.V8DIR).mkdir(parents=True, exist_ok=True); (out / "v11").mkdir(parents=True, exist_ok=True)
    if not (out / "v8_scoreboard.csv").exists():
        pd.DataFrame(columns=["task", "participant", "best_baseline"]).to_csv(out / "v8_scoreboard.csv", index=False)
    v11.TASKS[tag] = (str(work), (t0, t1), a.rest, fr.V8DIR)
    for f in files:
        P = Path(f).stem
        if (out / f"row_{tag}_{P}.csv").exists():
            continue                                                   # unit already done (never run twice)
        info_f = out / f"info_{tag}_{P}.csv"
        d = folds.load(Path(f))
        y = d["y"] - d["y"].min(); times = d["times"]; sf = 1.0 / np.median(np.diff(times))
        seed = seeds[P]
        # reference column: the published sensitivity analysis on the same planted code
        lda = sa.one(Path(f), (t0, t1), a.kind, a.alpha, seed)
        scale = scale_of(d["X"], times, (t0, t1), sf, a.kind)
        ref = ref_amplitude(Path(a.ref_dir) / Path(f).name if a.ref_dir else f, (r0, r1), a.kind)
        info = dict(dataset=a.name, kind=a.kind, alpha=a.alpha, participant=P, seed=seed, scale=scale,
                    amp_data_units=a.alpha * scale, ref_amplitude=ref, fraction_of_ref=a.alpha * scale / ref,
                    lda_acc=lda["acc"], lda_null_mean=lda["null_mean"], lda_p=lda["p"], chance=lda["chance"])
        pd.DataFrame([info]).to_csv(info_f, index=False)
        print("INFO", info, flush=True)
        if a.lda_only:
            continue
        pp = work / f"{P}.npz"
        Xp = sa.plant(d["X"], y, times, (t0, t1), sf, a.kind, a.alpha, seed)
        np.savez(pp, **{k: (Xp if k == "X" else v) for k, v in d.items()})
        del Xp, d
        row = dict(dataset=tag, participant=P)
        try:
            t = time.time()
            v8.run(str(pp), t0, t1, a.rest, str(out / fr.V8DIR), tag, 10**9)
            row["sec_v8"] = round(time.time() - t); t = time.time()
            v11.run(tag, P, str(out / "v11"), None, str(out), True)
            z = np.load(out / "v11" / f"{tag}_{P}.npz"); s = z["scored"]
            for k in ["v11", "v8"] + [f for f in z.files if f.startswith("test_")]:
                row[k.replace("test_", "e:")] = balanced_accuracy_score(z["y"][s], z[k][s].argmax(1))
            row["sec_v11"] = round(time.time() - t); row["status"] = "ok"
        except Exception as e:  # noqa: BLE001  reported as failed, never rerun with changed settings
            row["status"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
            traceback.print_exc()
        row.update(lda_acc=info["lda_acc"], chance=info["chance"])
        print("ROW", {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame([row]).to_csv(out / f"row_{tag}_{P}.csv", index=False)
        pp.unlink()                                                    # planted copy only; originals untouched
    print("E1_DONE", tag, flush=True)


if __name__ == "__main__":
    main()
