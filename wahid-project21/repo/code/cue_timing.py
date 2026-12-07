"""Timing of the untriggered cues and trigger cross-talk (response to review).

Cue timing: the action, silent-naming and overt cues carry no trigger and were placed 2, 4 and 6 s
after the picture trigger. Each cue changes the screen, so it should evoke a visual field at a
fixed latency. Per participant and block, the root mean square over sensors of the block-averaged
field is computed around each step onset; its peak latency (50-300 ms) is compared across blocks
with that of the triggered picture onset. Drift or jitter of the cue timing would show as a larger
spread of the cue peaks.

Cross-talk: the object code is sent on three analog lines at picture onset. If they coupled into
the MEG sensors, the object would be decodable before any visual response; shrinkage LDA on
20 ms bins of 0-60 ms after picture onset, leave-one-block-out, within-block permutation test.

    python code/cue_timing.py derivatives/epochs --out results/cue_timing.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import folds
import stats
from sensitivity import lda_fold

SF = 200.0
ONSETS = {"picture": 0.0, "action": 2.0, "silent": 4.0, "overt": 6.0}


def peak_latency(X, times, t0):
    sel = (times >= t0 - 0.1) & (times < t0 + 0.4)
    base = (times >= t0 - 0.1) & (times < t0)
    ev = X[..., sel].mean(0)
    ev = ev - X[..., base].mean((0, 2))[:, None]
    gfp = np.sqrt((ev ** 2).mean(0))
    tt = times[sel] - t0
    win = (tt >= 0.05) & (tt <= 0.3)
    return tt[win][np.argmax(gfp[win])], gfp[win].max() / gfp[tt < 0].mean()


def crosstalk(d):
    y, block = d["y"] - d["y"].min(), d["block"]
    X = d["X"][..., (d["times"] >= 0) & (d["times"] < 0.06)]
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(X[tr])
        Xtr, ktr = prep.transform(X[tr])
        Xte, kte = prep.transform(X[te])
        p = np.full(te.sum(), -1)
        p[kte] = lda_fold(folds.bin_time(Xtr[ktr], SF, 0.02), y[tr][ktr], folds.bin_time(Xte[kte], SF, 0.02))
        pred[te] = p
    return y, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/cue_timing.csv"))
    a = ap.parse_args()
    rows, P = [], stats.Participants(a.epochs)
    for p in sorted(a.epochs.glob("sub-*.npz")):
        d = folds.load(p)
        prep = folds.FoldPrep().fit(d["X"])
        Xs = prep.transform(d["X"])[0]
        for step, t0 in ONSETS.items():
            lat = [peak_latency(Xs[d["block"] == b], d["times"], t0) for b in np.unique(d["block"])]
            lat = np.array(lat)
            rows.append(dict(participant=p.stem, analysis=f"peak latency, {step}", value=1000 * lat[:, 0].mean(),
                             sd=1000 * lat[:, 0].std(ddof=1), snr=lat[:, 1].mean()))
        y, pred = crosstalk(d)
        np.save(Path("results/preds") / f"checks_lda_crosstalk_0-60ms_{p.stem}.npy", pred)
        print(p.stem, [f"{r['analysis'][14:]} {r['value']:.0f}+-{r['sd']:.0f} ms" for r in rows[-4:]], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.groupby("analysis")[["value", "sd", "snr"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
