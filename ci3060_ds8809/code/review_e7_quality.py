"""Review round E7 (docs/v11_plan.md, "Review round", E7): recording quality and the Nieto covert trace.

Frozen pooled decoder (v8.run then v11.run, unchanged; same calls as code/review_e1_planted.py), Nieto inner
(or, as the positive control, Nieto pronounced: --task pronounced, unplanted only), dev window 1.5-3.5 s, same folds (v8's own block folds). One unit = one participant x one condition.

Conditions (fixed before running):
  chNN_<code>    channel reduction 128 -> NN in {64, 32, 14}. Subsets below, fixed before any run: the BioSemi-128
                 electrodes closest (Hungarian assignment on angle, MNE standard montages) to the BioSemi-64 and
                 BioSemi-32 layouts and, for 14, to the Emotiv EPOC positions used by FEIS (AF3 F7 F3 FC5 T7 P7 O1
                 O2 P8 T8 FC6 F4 F8 AF4, standard_1005). X and rest are both reduced.
  nzKKK_<code>   noise at 128 channels: spatially white (independent per channel) noise with a 1/f^b spectrum, b
                 fitted to the participant's rest spectrum (channel-mean Welch PSD, 1-40 Hz, log-log line); each
                 channel's noise variance = K/100 x that channel's background variance, K in {50, 100, 200}, where
                 background = the clean epochs' variance in the decoding window (all trials; the rest segments carry
                 2-3x more slow-drift variance, so they set the spectral shape only). Added to every
                 epoch and every rest segment; seed = 7000 + 10 x file index + level index.
  <code>         none (unplanted) or a planted code from code/sensitivity_audit.plant (kinds evoked, power; alpha
                 0.05 or 0.10; seed = file index, so the same code as E1), planted on the clean 128-channel data
                 BEFORE channel reduction or noise.
    python code/review_e7_quality.py EPOCHS WORK OUT [--task inner|pronounced] --cond chNN|nzKKK --code none|evoked|power [--alpha A] [--only ..]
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
from scipy.signal import welch
from sklearn.metrics import balanced_accuracy_score

import folds
import sensitivity_audit as sa
import v8
import v11
import v11_final_run as fr

WINDOW, REST = (1.5, 3.5), "separate"    # v11.TASKS["nieto_inner"] and ["nieto_pronounced"] (window, rest)
NOISE = {"nz050": 0.5, "nz100": 1.0, "nz200": 2.0}
SUBSETS = {
    64: ['A1', 'A3', 'A5', 'A7', 'A10', 'A15', 'A17', 'A19', 'A21', 'A23', 'A25', 'A28', 'A30', 'A32', 'B4', 'B7', 'B10', 'B11', 'B12', 'B14', 'B16', 'B18', 'B19', 'B20', 'B22', 'B24', 'B26', 'B27', 'B29', 'B31', 'C4', 'C6', 'C7', 'C8', 'C11', 'C12', 'C14', 'C16', 'C17', 'C19', 'C21', 'C23', 'C24', 'C25', 'C27', 'C29', 'C30', 'D4', 'D6', 'D7', 'D8', 'D10', 'D12', 'D14', 'D17', 'D19', 'D21', 'D23', 'D24', 'D26', 'D28', 'D30', 'D31', 'D32'],
    32: ['A1', 'A7', 'A15', 'A17', 'A19', 'A23', 'A28', 'A30', 'B4', 'B11', 'B16', 'B19', 'B22', 'B26', 'B29', 'C4', 'C7', 'C11', 'C14', 'C16', 'C21', 'C24', 'C27', 'C29', 'D4', 'D7', 'D10', 'D17', 'D19', 'D23', 'D26', 'D31'],
    14: ['A10', 'A16', 'A29', 'B7', 'B14', 'B29', 'C4', 'C7', 'C15', 'C28', 'D4', 'D7', 'D10', 'D24'],
}


def one_over_f_noise(rest, bg_var, sf, shape_list, k, rng):
    """List of arrays (one per input shape): independent per channel, PSD ~ 1/f^b fitted to the channel-mean rest
    PSD over 1-40 Hz, per-channel variance k x bg_var (per channel)."""
    f, p = welch(rest.astype(np.float64), fs=sf, nperseg=min(rest.shape[-1], int(sf)), axis=-1)
    pm = p.mean(axis=(0, 1)); m = (f >= 1) & (f <= 40)
    b = -np.polyfit(np.log10(f[m]), np.log10(pm[m]), 1)[0]
    target = k * np.asarray(bg_var, dtype=np.float64)                      # per channel
    out = []
    for shp in shape_list:
        n = shp[-1]; w = rng.standard_normal(shp)
        fr_ = np.fft.rfftfreq(n, 1 / sf); g = np.zeros_like(fr_); g[1:] = np.maximum(fr_[1:], 1.0) ** (-b / 2)
        z = np.fft.irfft(np.fft.rfft(w, axis=-1) * g, n=n, axis=-1)
        z /= z.std(axis=(0, 2), keepdims=True)
        out.append(z * np.sqrt(target)[None, :, None])
    return out, float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("work"); ap.add_argument("out")
    ap.add_argument("--cond", required=True, choices=[f"ch{n}" for n in SUBSETS] + list(NOISE))
    ap.add_argument("--code", required=True, choices=["none", "evoked", "power"])
    ap.add_argument("--alpha", type=float); ap.add_argument("--only", nargs="*")
    ap.add_argument("--task", default="inner", choices=["inner", "pronounced"])
    a = ap.parse_args()
    if a.task == "pronounced" and a.code != "none":
        raise SystemExit("the pronounced positive control is unplanted only")
    if a.code != "none" and a.alpha not in (0.05, 0.10):
        raise SystemExit("alpha must be 0.05 or 0.10 for a planted code")
    t0, t1 = WINDOW
    tag = f"nieto_{a.task}_e7_{a.cond}_" + ("none" if a.code == "none" else f"{a.code}_a{int(round(100 * a.alpha)):02d}")
    files = sorted(glob.glob(os.path.join(a.epochs, "sub-*.npz")))
    if len(files) != 10:
        raise SystemExit(f"expected 10 Nieto files, found {len(files)}")          # seeds = index in the full set
    seeds = {Path(f).stem: i for i, f in enumerate(files)}
    if a.only:
        files = [f for f in files if Path(f).stem in a.only]
    work = Path(a.work) / tag; work.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) / tag
    (out / fr.V8DIR).mkdir(parents=True, exist_ok=True); (out / "v11").mkdir(parents=True, exist_ok=True)
    if not (out / "v8_scoreboard.csv").exists():
        pd.DataFrame(columns=["task", "participant", "best_baseline"]).to_csv(out / "v8_scoreboard.csv", index=False)
    v11.TASKS[tag] = (str(work), WINDOW, REST, fr.V8DIR)
    for f in files:
        P = Path(f).stem
        if (out / f"row_{tag}_{P}.csv").exists():
            continue
        d = dict(folds.load(Path(f)))
        y = d["y"] - d["y"].min(); times = d["times"]; sf = 1.0 / np.median(np.diff(times)); seed = seeds[P]
        row = dict(dataset=tag, participant=P, task=a.task, seed=seed, cond=a.cond, code=a.code, alpha=a.alpha or 0.0)
        sel = (times >= t0 - 1e-9) & (times < t1 - 1e-9)
        bg = d["X"][..., sel].astype(np.float64).var(axis=(0, 2))           # clean background, before planting
        if a.code != "none":
            d["X"] = sa.plant(d["X"], y, times, (t0, t1), sf, a.code, a.alpha, seed)
        if a.cond.startswith("ch"):
            keep = SUBSETS[int(a.cond[2:])]; names = [str(c) for c in d["ch_names"]]
            idx = np.array([names.index(c) for c in keep])
            d["X"] = d["X"][:, idx]; d["rest"] = d["rest"][:, idx]; d["ch_names"] = d["ch_names"][idx]
            row["n_ch"] = len(idx)
        else:
            li = list(NOISE).index(a.cond)
            rng = np.random.default_rng(7000 + 10 * seed + li)
            (nx, nr), b = one_over_f_noise(d["rest"], bg, sf, [d["X"].shape, d["rest"].shape], NOISE[a.cond], rng)
            d["X"] = (d["X"] + nx).astype(d["X"].dtype); d["rest"] = (d["rest"] + nr).astype(d["rest"].dtype)
            row.update(n_ch=d["X"].shape[1], noise_k=NOISE[a.cond], noise_slope=b)
        pp = work / f"{P}.npz"
        np.savez(pp, **d); del d
        try:
            t = time.time()
            v8.run(str(pp), t0, t1, REST, str(out / fr.V8DIR), tag, 10**9)
            row["sec_v8"] = round(time.time() - t); t = time.time()
            v11.run(tag, P, str(out / "v11"), None, str(out), True)
            z = np.load(out / "v11" / f"{tag}_{P}.npz"); s = z["scored"]
            for k in ["v11", "v8"] + [q for q in z.files if q.startswith("test_")]:
                row[k.replace("test_", "e:")] = balanced_accuracy_score(z["y"][s], z[k][s].argmax(1))
            row["chance"] = 1.0 / len(np.unique(z["y"][s]))
            row["sec_v11"] = round(time.time() - t); row["status"] = "ok"
        except Exception as e:  # noqa: BLE001  reported as failed, never rerun with changed settings
            row["status"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
            traceback.print_exc()
        print("ROW", {k: (round(100 * v, 1) if isinstance(v, float) and k in ("v11", "v8") else v) for k, v in row.items()}, flush=True)
        pd.DataFrame([row]).to_csv(out / f"row_{tag}_{P}.csv", index=False)
        pp.unlink()
    print("E7_DONE", tag, flush=True)


if __name__ == "__main__":
    main()
