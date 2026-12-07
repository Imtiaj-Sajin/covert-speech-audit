"""dev-only: evoked expert, matrix-log-normal expert, and their reliability-weighted product (MEG blocks 1-8)."""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
import forward_v4 as v4, forward_v6 as v6

def run(path, t0, t1, rest, devmax):
    X, y, block, times, S = v6.load(path, t0, t1, rest)
    dev = block <= devmax if devmax else np.ones(len(y), bool)
    Cb = v6.broadband_cov(X, times, t0, t1)
    classes = np.unique(y); res = dict(evoked=0, matlog=0, both_eq=0, both_w=0)
    lp = lambda a: a - v6.logsumexp(a, axis=1, keepdims=True)
    for b in np.unique(block[dev]):
        tr, te = dev & (block != b), block == b
        _, ev, rel_e = v4.fit_predict(S, y, block, tr, te, 16, return_ev=True)
        F = v6.matlog_from_cov(Cb, tr)
        lq = v6.lda_logp(F, y, tr, te)
        idx = np.where(tr)[0]; hit = 0
        for bb in np.unique(block[tr]):
            itr = np.zeros(len(y), bool); ite = np.zeros(len(y), bool)
            itr[idx[block[tr] != bb]] = True; ite[idx[block[tr] == bb]] = True
            Fi = v6.matlog_from_cov(Cb, itr)
            hit += (classes[v6.lda_logp(Fi, y, itr, ite).argmax(1)] == y[ite]).sum()
        rel_q = max(hit / tr.sum() - 1 / len(classes), 0)
        we, wq = (rel_e, rel_q) if rel_e + rel_q > 0 else (1, 1)
        res["evoked"] += (classes[ev.argmax(1)] == y[te]).sum()
        res["matlog"] += (classes[lq.argmax(1)] == y[te]).sum()
        res["both_eq"] += (classes[(lp(ev) + lq).argmax(1)] == y[te]).sum()
        res["both_w"] += (classes[(we * lp(ev) + wq * lq).argmax(1)] == y[te]).sum()
    n = dev.sum(); row = dict(participant=Path(path).stem, **{a: v / n for a, v in res.items()})
    print(row, flush=True); return row

ap = argparse.ArgumentParser(); ap.add_argument("epochs"); ap.add_argument("out")
ap.add_argument("--window"); ap.add_argument("--rest"); ap.add_argument("--devmax", type=int, default=8)
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args(); t0, t1 = (float(v) for v in a.window.split(":"))
from joblib import Parallel, delayed
df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(run)(f, t0, t1, a.rest, a.devmax) for f in sorted(glob.glob(a.epochs + "/*.npz"))))
df.to_csv(a.out, index=False); print((100 * df.drop(columns="participant").mean()).round(1).to_string())
