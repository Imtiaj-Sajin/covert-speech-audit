"""Replication of the frozen transform (docs/infomax_plan.md): sampling theory (Nyquist-minimal Fourier
representation, cut-off 12 Hz) against the reference (100 ms bins), with the information probe of
code/info_probe.py, on a dataset not used for the choice. No other transform is run.

    python code/replicate_frozen.py F:/ci_data/karaone_deriv/karaone karaone results/replicate_karaone.csv --jobs 8
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_1samp

import info_probe as ip

NAMES = ["reference_bins", "sampling_theory"]


def one(path, window, t0, t1):
    d = np.load(path)
    times, y, block = d["times"], d["y"], d["block"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"][..., (times >= t0) & (times < t1)].astype(np.float64)
    r = ip.probe(X, y, block, sf, NAMES)
    print(path.stem, window, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return [dict(participant=path.stem, window=window, transform=k, bits=v) for k, v in r.items()]


def main():
    src, dataset, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    win = ip.WINDOW_SETS[dataset]
    rows = sum(Parallel(n_jobs=jobs)(delayed(one)(p, w, *win[w]) for p in sorted(src.glob("sub-*.npz"))
                                     for w in win), [])
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pv = df.pivot_table(index=["participant", "window"], columns="transform", values="bits")
    pv["gain"] = pv["sampling_theory"] - pv["reference_bins"]
    for w in win:
        g = pv.xs(w, level="window")
        print(f"{w:9s} reference {g.reference_bins.mean():.4f}  sampling {g.sampling_theory.mean():.4f} bits  "
              f"gain {g.gain.mean():+.4f} (p={ttest_1samp(g.gain, 0, alternative='greater').pvalue:.4f}, "
              f"{int((g.gain > 0).sum())}/{len(g)} participants)  "
              f"sampling info p={ttest_1samp(g.sampling_theory, 0, alternative='greater').pvalue:.4f}", flush=True)


if __name__ == "__main__":
    main()
