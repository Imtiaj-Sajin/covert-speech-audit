"""Run the information probe (code/info_probe.py) on any epoch folder with explicit windows.

Windows are given as name=start:end in seconds relative to the epochs' time zero, e.g. for Chisco
(epochs aligned on reading onset; code/prepare_chisco.py): rest=-1:0 reading=0:5 imagined=5:8.3.
--transforms all runs every transform of info_probe; otherwise a comma-separated list.
Writes <out> (one row per participant, window, transform) and <out stem>_summary.csv.

    python code/probe_windows.py F:/ci_data/chisco_deriv/chisco results/probe_chisco.csv \
        --windows rest=-1:0 reading=0:5 imagined=5:8.3 --transforms all --jobs 2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_1samp

import info_probe as ip
import math_battery as mb


def one(path, window, t0, t1, names):
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    r = ip.probe(X, y, block, sf, names)
    print(path.stem, window, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return [dict(participant=path.stem, window=window, tf=k, bits=v) for k, v in r.items()]


def summarise(df):
    ref = df[df.tf == "reference_bins"].set_index(["participant", "window"]).bits
    df = df.assign(gain=df.bits - df.set_index(["participant", "window"]).index.map(ref).values)
    rows = []
    for (w, t), g in df.groupby(["window", "tf"], sort=False):
        rows.append(dict(window=w, transform=t, bits=g.bits.mean(),
                         p_info=ttest_1samp(g.bits, 0, alternative="greater").pvalue,
                         gain=g.gain.mean(),
                         p_gain=ttest_1samp(g.gain, 0, alternative="greater").pvalue if t != "reference_bins" else np.nan,
                         gain_participants=int((g.gain > 0).sum()), n=len(g)))
    s = pd.DataFrame(rows)
    for col in ("p_info", "p_gain"):
        s["holm_" + col] = np.nan
        for w in s.window.unique():
            m = (s.window == w) & (s.transform != "reference_bins")
            s.loc[m, "holm_" + col] = mb.holm(s.loc[m, col].fillna(1.0))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--windows", nargs="+", required=True)
    ap.add_argument("--transforms", default="all")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    win = {w.split("=")[0]: tuple(float(v) for v in w.split("=")[1].split(":")) for w in a.windows}
    names = list(ip.TRANSFORMS) if a.transforms == "all" else a.transforms.split(",")
    if "reference_bins" not in names:
        names = ["reference_bins"] + names
    rows = sum(Parallel(n_jobs=a.jobs)(delayed(one)(p, w, *win[w], names)
                                       for p in sorted(a.epochs.glob("sub-*.npz")) for w in win), [])
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    s = summarise(df)
    s.to_csv(a.out.with_name(a.out.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 220)
    for w in win:
        print("\n==", w)
        print(s[s.window == w].sort_values("gain", ascending=False).drop(columns="window").round(4)
              .to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
