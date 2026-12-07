import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd
import forward_v4 as v4, forward_v6 as v6

def run(path, t0, t1, rest, devmax, nsub, k):
    X, y, block, times, S = v6.load(path, t0, t1, rest)
    dev = block <= devmax
    Cs, nus = zip(*[v6.band_covs(X, times, t0, t1, b, nsub) for b in v6.BANDS6])
    classes = np.unique(y); res = dict(evoked=0, logpow=0, logpow_hi=0, both=0, both_lp=0)
    lp = lambda a: a - v6.logsumexp(a, axis=1, keepdims=True)
    for b in np.unique(block[dev]):
        tr, te = dev & (block != b), block == b
        _, ev, _ = v4.fit_predict(S, y, block, tr, te, v6.K_EVOKED, return_ev=True)
        F = v6.logpow_features(Cs, tr, y, k)
        l1 = v6.lda_logp(F, y, tr, te)
        Fh = v6.logpow_features(Cs[3:], tr, y, k)
        l2 = v6.lda_logp(Fh, y, tr, te)
        res["evoked"] += (classes[ev.argmax(1)] == y[te]).sum()
        res["logpow"] += (classes[l1.argmax(1)] == y[te]).sum()
        res["logpow_hi"] += (classes[l2.argmax(1)] == y[te]).sum()
        res["both"] += (classes[(lp(ev) + l1).argmax(1)] == y[te]).sum()
        res["both_lp"] += (classes[(lp(ev) + 0.3 * l1).argmax(1)] == y[te]).sum()
    n = dev.sum(); row = dict(participant=Path(path).stem, **{a: v / n for a, v in res.items()})
    print(row, flush=True); return row

ap = argparse.ArgumentParser(); ap.add_argument("epochs"); ap.add_argument("out")
ap.add_argument("--window"); ap.add_argument("--rest"); ap.add_argument("--devmax", type=int, default=8)
ap.add_argument("--nsub", type=int, default=4); ap.add_argument("--k", type=int, default=8)
a = ap.parse_args(); t0, t1 = (float(v) for v in a.window.split(":"))
from joblib import Parallel, delayed
df = pd.DataFrame(Parallel(n_jobs=7)(delayed(run)(f, t0, t1, a.rest, a.devmax, a.nsub, a.k) for f in sorted(glob.glob(a.epochs + "/*.npz"))))
df.to_csv(a.out, index=False); print((100 * df.drop(columns="participant").mean()).round(1).to_string())
