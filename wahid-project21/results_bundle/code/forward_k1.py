"""KaraOne overt, development only: our own covariance expert pooled with the evoked and power experts.

Experts (leave-one-block-out; everything fitted on training blocks):
  e    evoked (forward_v4, top-3 slices), rest-whitened, as in v6
  q    log-normal band power (forward_v6.logpow_features, 7 bands x 4 sub-windows x 8), as in v6
  cbb  matrix-log covariance, 1-95 Hz, shrinkage LDA, after folds.FoldPrep
  cpb  the same per band of v6.BANDS6, one LDA per band, log-probabilities summed
Pool: normalised log-probabilities weighted by inner leave-one-block-out accuracy above chance.
bacc is scored on the test trials FoldPrep keeps (as the classical baselines); bacc_all on every trial.
FoldPrep is fitted on the outer training blocks and reused in the inner loop (it uses no labels).

    python code/forward_k1.py ../data/karaone results/forward/k_dev1
"""
import glob
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "2"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

import forward_v6 as v6  # first: sets the FV4_* defaults before forward_v4 is imported
import forward_v4 as v4
import forward_decoder as fd
import folds

DEV = ["sub-MM05", "sub-MM08", "sub-MM09", "sub-MM10", "sub-MM11", "sub-MM12"]
T0, T1, R0, R1 = 5.05, 7.05, -7.0, -2.0
EXPERTS = ["e", "q", "cbb", "cpb"]
POOLS = {"pool_all": EXPERTS, "pool_e_q_cbb": ["e", "q", "cbb"], "pool_e_q_cpb": ["e", "q", "cpb"],
         "pool_e_q": ["e", "q"]}


def norm(lp):
    return lp - logsumexp(lp, axis=1, keepdims=True)


def ridge(C):
    C = C[:, 0]
    p = C.shape[-1]
    return C + 1e-3 * np.trace(C.mean(0)) / p * np.eye(p)


def cov_expert(Cs, y, tr, te):
    return norm(sum(v6.lda_logp(v6.matlog_from_cov(C, tr), y, tr, te) for C in Cs))


def run(path, out):
    name = Path(path).stem
    assert name in DEV
    d = np.load(path)
    X, y, block, times = d["X"], d["y"], d["block"], d["times"]
    win = (times >= T0 - 1e-9) & (times < T1 - 1e-9)
    S = fd.wave(X, times, T0, T1, 0.0)
    S = np.einsum("ij,njt->nit", fd.whitener(fd.wave(X, times, R0, R1, 0.0)), S)
    Cq = [v6.band_covs(X, times, T0, T1, b, 4)[0] for b in v6.BANDS6]
    classes = np.unique(y)
    n, C = len(y), len(classes)
    lp = {k: np.zeros((n, C)) for k in EXPERTS}
    rel = {k: [] for k in EXPERTS}
    pools = {k: np.zeros(n, int) - 1 for k in POOLS}
    kept = np.zeros(n, bool)
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(X[tr][..., win])
        _, keep = prep.transform(X[..., win])
        kept[te] = keep[te]
        Xs = (X[:, prep.good] - prep.center.astype(np.float32)) / prep.scale.astype(np.float32)
        Cbb = [ridge(v6.band_covs(Xs, times, T0, T1, (1, 95), 1)[0])]
        Cpb = [ridge(v6.band_covs(Xs, times, T0, T1, bd, 1)[0]) for bd in v6.BANDS6]

        def experts(a, z):
            """log-probabilities of the four experts, trained on mask a, for the trials in mask z."""
            _, ev, _ = v4.fit_predict(S, y, block, a, z, min(16, S.shape[1]), return_ev=True)
            return {"e": norm(ev),
                    "q": norm(v6.lda_logp(v6.logpow_features(Cq, a, y, 8), y, a, z)),
                    "cbb": cov_expert(Cbb, y, a & keep, z),
                    "cpb": cov_expert(Cpb, y, a & keep, z)}

        hit, tot = {k: 0 for k in EXPERTS}, 0
        for ib in np.unique(block[tr]):
            a, z = tr & (block != ib), block == ib
            for k, v in experts(a, z).items():
                hit[k] += (classes[v.argmax(1)] == y[z]).sum()
            tot += z.sum()
        w = {k: max(hit[k] / tot - 1.0 / C, 0.0) for k in EXPERTS}
        for k, v in experts(tr, te).items():
            lp[k][te] = v
            rel[k].append(w[k])
        for pname, members in POOLS.items():
            ww = np.array([w[k] for k in members])
            if ww.sum() == 0:
                ww = np.ones(len(members))
            pools[pname][te] = classes[sum(wi * lp[k][te] for wi, k in zip(ww, members)).argmax(1)]
        print(name, "block", b, {k: round(float(w[k]), 3) for k in w}, flush=True)
    preds = {**{k: classes[lp[k].argmax(1)] for k in EXPERTS}, **pools}
    row = dict(participant=name, n=n, n_kept=int(kept.sum()))
    for k, p in preds.items():
        row[k] = 100 * balanced_accuracy_score(y[kept], p[kept])
    for k, p in preds.items():
        row[k + "_all"] = 100 * balanced_accuracy_score(y, p)
    for k in EXPERTS:
        row["rel_" + k] = float(np.mean(rel[k]))
    np.savez(f"{out}_{name}.npz", y=y, block=block, kept=kept, **{"lp_" + k: v for k, v in lp.items()},
             **{"rel_" + k: np.array(v) for k, v in rel.items()})
    print(row, flush=True)
    return row


if __name__ == "__main__":
    epochs, out = sys.argv[1], sys.argv[2]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(glob.glob(os.path.join(epochs, "*.npz"))) if Path(f).stem in DEV]
    assert len(files) == len(DEV)
    df = pd.DataFrame(Parallel(n_jobs=len(DEV))(delayed(run)(f, out) for f in files))
    df.to_csv(out + ".csv", index=False)
    print(df.round(1).T.to_string())
    print("MEAN\n", df.mean(numeric_only=True).round(2).to_string())
    print("K_DONE")
