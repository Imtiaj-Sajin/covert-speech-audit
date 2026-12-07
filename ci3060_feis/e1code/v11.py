"""v11 (development, docs/v11_plan.md): v8 + the benchmark's covariance baselines as experts + pooling rules.

Experts
  v8's 7 experts (x xfb xtw xlag fbts e q): reused from v8's saved npz (inner and test log-probabilities, same folds;
  the outer folds are re-derived and asserted identical, as code/v10.py). v8's x IS the benchmark's xDAWN + tangent space
  (same pipeline), so it is not added twice.
  flag --baselines (default on): the benchmark's baselines, fitted on the training trials of each (inner or outer) fold
  exactly as code/benchmark_classical.py (FoldPrep fitted on the outer training blocks, as v8 and v9sl):
    bfbts  filter-bank tangent space, ALL channels, bands 4-8 8-13 13-20 20-30 30-45 Hz, OAS, standardised logreg
    bts    OAS covariance + tangent space + logreg
    bmdm   OAS covariance + MDM (pyriemann's predict_proba: softmax of minus squared Riemannian distances)
    blbp   LDA on log band power (standardised, shrinkage LDA)
Pooling (code/v11_pool.py), all on v8's grouped inner folds of each outer fold's training trials:
  pool / floor (flag 2) / fb_pool, fb_floor (flag 3, margin 1 point) / best; each with v8's experts only ('8_' prefix)
  and with all experts ('a_' prefix). The v11 output is CHOSEN, fixed before any v11 outer result was seen.
Augmentation (flag 4): not implemented yet.

Saved per participant: y, block, scored, test_<k> and inner_<k>_<b> for every expert, tr_<b>, te_<b>,
out_<variant> for every pooling variant, v11. Offline re-pooling: code/v11_offline.py.

    python -u code/v11.py TASK --out DIR [--jobs 2] [--only sub-..] [--data EPOCHS_DIR] [--v8root results/forward]
"""
import argparse
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import folds
import forward_v6 as v6
from v11_pool import decide, inner_groups

# task: epochs folder, window, rest, folder of v8's saved npz (copied from v9sl.TASKS / v10; local paths)
M = "E:/tmp/kout/math/repo/derivatives/epochs"
K = "E:/ci_data/karaone_deriv/karaone"
F = "E:/ci_data/feis_deriv/feis"
N = "E:/ci_data/nieto_deriv"
TASKS = {
    "meg_picture": (M, (0, 2), "separate", "v8_rest"), "meg_action": (M, (2, 4), "separate", "v8_rest"),
    "meg_silent": (M, (4, 6), "separate", "v8_rest"), "meg_overt": (M, (6, 8), "separate", "v8"),
    "karaone_overt": (K, (5.05, 7.05), "-7:-2", "v8_k2"),
    "feis_stimulus": (F, (-6, -4), "10:15", "v8_rest"), "feis_overt": (F, (5, 7), "10:15", "v8_rest"),
    "feis_imagined": (F, (0, 2), "10:15", "v8_rest"),
    "nieto_pronounced": (N + "/pronounced", (1.5, 3.5), "separate", "v8"),
    "nieto_visualized": (N + "/visualized", (1.5, 3.5), "separate", "v8_rest"),
    "nieto_inner": (N + "/inner", (1.5, 3.5), "separate", "v8"),
}
V8 = ["x", "xfb", "xtw", "xlag", "fbts", "e", "q"]
BASE = ["bfbts", "bts", "bmdm", "blbp"]
FB = [(4, 8), (8, 13), (13, 20), (20, 30), (30, 45)]           # benchmark_classical.FB
LBP = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]            # benchmark_classical.BANDS
FLOOR = np.log(1e-12)
VARIANTS = ["pool", "floor", "fb_pool", "fb_floor", "best"]
CHOSEN = "a_pool"     # fixed 2026-12-06 before any v11 outer result: v8's rule over v8 + baseline experts


def bandpass(X, sf, lo, hi):
    sos = butter(4, [lo, min(hi, 0.45 * sf)], btype="band", fs=sf, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def norm(a):
    from scipy.special import logsumexp
    return a - logsumexp(a, axis=1, keepdims=True)


def pad(lp, have, want):
    if len(have) == len(want):
        return lp
    out = np.full((len(lp), len(want)), FLOOR)
    out[:, np.searchsorted(want, have)] = lp
    return out


def logreg():
    return LogisticRegression(C=1.0, max_iter=2000)


def baselines(cache, y, itr, ite, every):
    """benchmark baselines fitted on itr, log-probabilities (normalised, padded) for ite."""
    out, fits = {}, {}
    parts = []
    for B in cache["fb"]:
        ts = make_pipeline(Covariances("oas"), TangentSpace()).fit(B[itr])
        parts.append(ts.transform(B[itr | ite]))
    idx = np.flatnonzero(itr | ite)
    Z = np.concatenate(parts, 1)
    pos = np.searchsorted(idx, np.flatnonzero(itr)), np.searchsorted(idx, np.flatnonzero(ite))
    fits["bfbts"] = (make_pipeline(StandardScaler(), logreg()), Z[pos[0]], Z[pos[1]])
    Cv = cache["cov"]
    fits["bts"] = (make_pipeline(TangentSpace(), logreg()), Cv[itr], Cv[ite])
    fits["bmdm"] = (MDM(), Cv[itr], Cv[ite])
    P = cache["power"]
    fits["blbp"] = (make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                    P[itr], P[ite])
    for k, (clf, A, B) in fits.items():
        try:
            clf.fit(A, y[itr])
            with np.errstate(divide="ignore"):
                lp = np.log(clf.predict_proba(B))
            out[k] = norm(pad(np.maximum(lp, FLOOR), clf.classes_, every))
        except (np.linalg.LinAlgError, ValueError) as err:          # left out: uniform log-probabilities
            print("expert failed:", k, type(err).__name__, str(err)[:100], flush=True)
            out[k] = np.full((int(ite.sum()), len(every)), -np.log(len(every)))
    return out


def acc(y, lp):
    return balanced_accuracy_score(y, lp.argmax(1))


def run(task, P, outdir, data, v8root, use_base):
    dest = Path(outdir) / f"{task}_{P}.npz"
    if dest.exists():
        return
    start = time.time()
    folder, (t0, t1), rest, v8dir = TASKS[task]
    folder = data or folder
    d = np.load(Path(v8root) / v8dir / f"{task}_{P}.npz")
    X, yraw, block, times, _ = v6.load(str(Path(folder) / f"{P}.npz"), t0, t1, rest)
    sf = float(1.0 / np.median(np.diff(times)))
    rel = times - t0
    Xw = X[..., (rel >= -1e-9) & (rel < t1 - t0 - 1e-9)].astype(np.float32)
    del X
    classes, y = np.unique(yraw, return_inverse=True)
    assert np.array_equal(y, d["y"]) and np.array_equal(block, d["block"]), (task, P)
    n, C = len(y), len(classes)
    every = np.arange(C)
    names = V8 + (BASE if use_base else [])
    test = {k: np.zeros((n, C)) for k in names}
    outs = {f"{s}_{v}": np.zeros((n, C)) for s in ("8", "a") for v in VARIANTS}
    save, info_rows = {}, []
    scored = d["scored"]
    for key in sorted(k for k in d.files if k.startswith("te_")):
        b = key[3:]
        tr, te = d[f"tr_{b}"], d[key]
        inner = {k: np.zeros((n, C)) for k in names}
        for k in V8:
            inner[k][tr] = d[f"inner_{k}_{b}"]
            test[k][te] = d[f"test_{k}"][te]
        g, seen = inner_groups(y, block, tr)
        if use_base:
            tr0 = block != int(float(b))
            prep = folds.FoldPrep().fit(Xw[tr0])
            Xs, keep = prep.transform(Xw)
            assert np.array_equal(tr, tr0 & keep) and np.array_equal(te, (block == int(float(b))) & keep), (task, P, b)
            Xs = Xs.astype(np.float64)
            cache = {"fb": [bandpass(Xs, sf, lo, hi) for lo, hi in FB],
                     "cov": Covariances("oas").transform(Xs),
                     "power": np.concatenate([np.log(bandpass(Xs, sf, lo, hi).var(-1) + 1e-8) for lo, hi in LBP], 1)}
            del Xs
            for h in np.unique(g[tr]):
                ite, itr = tr & (g == h), tr & (g != h)
                for k, v in baselines(cache, y, itr, ite, every).items():
                    inner[k][ite] = v
            for k, v in baselines(cache, y, tr, te, every).items():
                test[k][te] = v
            del cache
        for s, nm in (("8", V8), ("a", names)):
            Lin = np.stack([inner[k][seen] for k in nm])
            Lte = np.stack([test[k][te] for k in nm])
            o, info = decide(Lin, y[seen], g[seen], Lte)
            for v in VARIANTS:
                outs[f"{s}_{v}"][te] = o[v]
            info_rows.append(f"{b}:{s}:best={nm[info['best']]}:fb_pool={int(info['fb_pool_pool'])}"
                             f":fb_floor={int(info['fb_floor_pool'])}:w={np.round(info['w_pool'], 2).tolist()}")
        for k in names:
            save[f"inner_{k}_{b}"] = inner[k][tr].astype(np.float32)
        save[f"tr_{b}"], save[f"te_{b}"] = tr, te
    s = scored
    res = {k: acc(y[s], test[k][s]) for k in names}
    res["v8"] = acc(y[s], d["pool"][s])
    res.update({k: acc(y[s], v[s]) for k, v in outs.items()})
    res["v11"] = res[CHOSEN]
    np.savez(dest, y=y, block=block, scored=s, v8=d["pool"], v11=outs[CHOSEN], chosen=np.array(CHOSEN),
             info=np.array(info_rows), **{f"test_{k}": test[k] for k in names},
             **{f"out_{k}": v for k, v in outs.items()}, **save)
    print(task, P, " ".join(f"{k}={100 * v:.1f}" for k, v in res.items()), f"{time.time() - start:.0f}s", flush=True)


def summarise(task, outdir, parts, v8root):
    sb = pd.read_csv(Path(v8root) / "v8_scoreboard.csv")
    rows = []
    for P in parts:
        f = Path(outdir) / f"{task}_{P}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        s = z["scored"]
        r = {k[5:]: acc(z["y"][s], z[k][s]) for k in z.files if k.startswith("test_")}
        r.update({k[4:]: acc(z["y"][s], z[k][s]) for k in z.files if k.startswith("out_")})
        r["v8"], r["v11"] = acc(z["y"][s], z["v8"][s]), acc(z["y"][s], z["v11"][s])
        bb = sb[(sb.task == task) & (sb.participant == P)]
        r["best_baseline"] = float(bb.best_baseline.iloc[0]) if len(bb) else np.nan
        rows.append(dict(participant=P, **r))
    df = pd.DataFrame(rows)
    df.to_csv(Path(outdir) / f"{task}.csv", index=False)
    print((100 * df.drop(columns="participant").mean()).round(2).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--data", default=None, help="epochs folder (overrides TASKS)")
    ap.add_argument("--v8root", default=str(ROOT / "results/forward"))
    ap.add_argument("--no-baselines", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    v8dir = TASKS[a.task][3]
    parts = a.only or pd.read_csv(Path(a.v8root) / v8dir / f"{a.task}.csv").participant.tolist()
    if a.jobs > 1:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.jobs)(delayed(run)(a.task, P, a.out, a.data, a.v8root, not a.no_baselines) for P in parts)
    else:
        for P in parts:
            run(a.task, P, a.out, a.data, a.v8root, not a.no_baselines)
    summarise(a.task, a.out, parts, a.v8root)
    print("V11_DONE", a.task, flush=True)


if __name__ == "__main__":
    main()
