"""Where is the information? Development blocks only (MEG blocks 1-8, leave-one-block-out).
Per participant: accuracy of the evoked v5 term, of each band's covariance term, of all bands summed,
and of evoked + covariance.

    python -W ignore code/v6_diagnose.py EPOCHS OUT.csv --window 6:8 --rest separate [--dev-blocks 1-8]
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

import forward_v4 as v4
import forward_v6 as v6


def run(path, t0, t1, rest, devmax, nsub):
    X, y, block, times, S = v6.load(path, t0, t1, rest)
    dev = block <= devmax if devmax else np.ones(len(y), bool)
    Cs, nus = zip(*[v6.band_covs(X, times, t0, t1, b, nsub) for b in v6.BANDS6])
    classes = np.unique(y)
    res = {f"band{b[0]}-{b[1]}": 0 for b in v6.BANDS6}
    res.update(evoked=0, cov_all=0, cov_hi=0, both=0, both_hi=0)
    for b in np.unique(block[dev]):
        tr, te = dev & (block != b), block == b
        _, ev, _ = v4.fit_predict(S, y, block, tr, te, v6.K_EVOKED, return_ev=True)
        res["evoked"] += (classes[ev.argmax(1)] == y[te]).sum()
        ll = []
        for bd, C, nu in zip(v6.BANDS6, Cs, nus):
            l = v6.cov_loglik([C], [nu], y, tr, te, v6.K_COV)
            ll.append(l)
            res[f"band{bd[0]}-{bd[1]}"] += (classes[l.argmax(1)] == y[te]).sum()
        tot = sum(ll); hi = sum(ll[3:])
        res["cov_all"] += (classes[tot.argmax(1)] == y[te]).sum()
        res["cov_hi"] += (classes[hi.argmax(1)] == y[te]).sum()
        # evoked evidence is a weighted sum of LDA log-probs; put both on a per-trial log-prob scale
        lp = lambda a: a - v6.logsumexp(a, axis=1, keepdims=True)
        res["both"] += (classes[(lp(ev) + lp(tot)).argmax(1)] == y[te]).sum()
        res["both_hi"] += (classes[(lp(ev) + lp(hi)).argmax(1)] == y[te]).sum()
    n = dev.sum()
    row = dict(participant=Path(path).stem, **{k: v / n for k, v in res.items()})
    print({k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs"); ap.add_argument("out")
    ap.add_argument("--window", required=True); ap.add_argument("--rest", required=True)
    ap.add_argument("--devmax", type=int, default=8)
    ap.add_argument("--nsub", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    t0, t1 = (float(v) for v in a.window.split(":"))
    from joblib import Parallel, delayed
    files = sorted(glob.glob(os.path.join(a.epochs, "*.npz")))
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.rest, a.devmax, a.nsub) for f in files))
    df.to_csv(a.out, index=False)
    print((100 * df.drop(columns="participant").mean()).round(1).to_string())


if __name__ == "__main__":
    main()
