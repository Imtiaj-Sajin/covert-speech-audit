"""Sensitivity of the proposed decoder: does it detect the planted codes of sensitivity.py?

The same codes (class-mean template or single-trial picture responses, estimated and drawn without
crossing the split) are planted in the silent-naming window, one fold at a time, and the full model
(articulation projection, run and time adversaries, carryover penalty, all at lambda = 0.3) decodes
them through the unchanged pipeline of train_tcn.py. Run one process per participant.

    python code/sensitivity_deep.py derivatives/epochs --subjects 1002 --out results/sens_full_1002.csv
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import folds
import train_tcn as T

MODES = {"template": (0.0, 0.1, 0.15, 0.2, 0.3, 0.5), "single": (0.0, 0.2, 0.3, 0.5, 1.0)}


def planted(d, b, alpha, single_trial, seed):
    """Epochs with the code added to the exact silent-naming window; b is the held-out block."""
    if alpha == 0:
        return d["X"]
    y, block, times = d["y"], d["block"], d["times"]
    tr, te = block != b, block == b
    s0, s1 = np.searchsorted(times, folds.WINDOWS["silent"])
    p0 = np.searchsorted(times, folds.WINDOWS["picture"][0])
    Xp = d["X"][..., p0:p0 + s1 - s0]
    grand = Xp[tr].mean(0)
    template = {c: Xp[tr & (y == c)].mean(0) - grand for c in np.unique(y)}
    X = d["X"].copy()
    rng = np.random.RandomState(seed + int(b))
    for i in range(len(y)):
        if single_trial:  # as in sensitivity.py: another trial of the object, same side of the split
            pool = np.flatnonzero((te if te[i] else tr) & (y == y[i]))
            code = Xp[rng.choice(pool[pool != i])] - grand
        else:
            code = template[y[i]]
        X[i, :, s0:s1] += alpha * code
    return X


def run(d, mode, alpha, seed):
    y = d["y"] - d["y"].min()
    args = SimpleNamespace(window="silent", no_artic=False, train_windows=[], lam_run=0.3, lam_tau=0.3,
                           lam_carry=0.3, nested=False, probe=False, save_ckpt=None)
    pred = np.full(len(y), -1)
    for b in np.unique(d["block"]):
        args.only_blocks = [b]
        p = T.run_participant({**d, "X": planted(d, b, alpha, mode == "single", seed)}, args, seed)[3]
        pred[d["block"] == b] = p[d["block"] == b]
    ok = pred >= 0
    return balanced_accuracy_score(y[ok], pred[ok]), int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    T.CFG.update(dropout=0.25, lr=1e-3, wd=1e-2, augment=False, arch="eegnet", carry_uncond=False, enc_kw={})
    rows = pd.read_csv(a.out).to_dict("records") if a.out.exists() else []  # resume
    done = {(r["participant"], r["seed"], r["mode"], r["alpha"]) for r in rows}
    for path in sorted(a.epochs.glob("sub-*.npz")):
        if a.subjects and path.stem.replace("sub-", "") not in a.subjects:
            continue
        d = folds.load(path)
        for seed in a.seeds:
            for mode, alphas in MODES.items():
                for alpha in alphas:
                    if mode == "single" and alpha == 0:  # identical to the template run at alpha 0
                        continue
                    if (path.stem, seed, mode, alpha) in done:
                        continue
                    ba, n = run(d, mode, alpha, seed)
                    rows.append(dict(participant=path.stem, seed=seed, mode=mode, alpha=alpha, balanced_acc=ba, n_kept=n))
                    print(path.stem, f"seed={seed} {mode} alpha={alpha} BA={ba:.3f}", flush=True)
                    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
