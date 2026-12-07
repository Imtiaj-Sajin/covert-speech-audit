"""Validity checks for the above-chance silent-naming accuracy of the latency-tolerant decoder.

The framework's decision rule applied to latency_decoder.py, leave-one-block-out, with preprocessing
fitted on training blocks:

  null      whole-pipeline permutation: labels permuted within blocks, then retrained and retested
  c1        the code before the picture appears (-0.5 to 0 s), which can only reflect trial order
  order     objects rarely repeat on consecutive trials, so the previous object predicts the current
            one. prev_*: the repeat rate, decoding the previous object from silent naming and from
            before the picture, and how often silent-naming predictions match the previous object
  course    fixed 1 s windows across the trial: a decay from the picture points to carryover, a rise
            after the silent-naming cue to a cue-locked code
  c2        decoders trained on the picture, action and overt steps, tested on silent naming
  remove    the object-discriminative spatial subspace of the picture or action step (training
            blocks) projected out of the silent window, then decoded
  c3        decoders trained and tested on covariance-matched Gaussian noise and phase-randomised data
  c4        overt-to-silent transfer, the articulation subspace projected out of the silent window,
            and the articulation components alone

    python code/latency_checks.py derivatives/epochs --out results/latency_checks.csv
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score

import articulation as ar
import folds
import latency_decoder as L
import validity_checks as V
import sensitivity as S

SFREQ = 200.0
N_REMOVE = 5  # spatial dimensions removed: at most (objects - 1) discriminant directions


def cut(d, t0, t1):
    return d["X"][..., (d["times"] >= t0) & (d["times"] < t1)]


DECODERS = {"latency": L.latency_fold, "lda": S.lda_fold}
DECODER = "latency"


def lobo(src, dst, y, block, decoder=None, transform=None):
    """Train on src, test on dst, per held-out block; returns predictions (-1 = rejected trial)."""
    decoder = decoder or DECODERS[DECODER]
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = (block != b) & (y >= 0), (block == b) & (y >= 0)
        prep = folds.FoldPrep().fit(src[tr])
        Xtr, ktr = prep.transform(src[tr])
        Xte, kte = prep.transform(dst[te])
        if transform is not None:
            P = transform(prep, tr, Xtr[ktr], y[tr][ktr])
            Xtr, Xte = np.einsum("cd,ndt->nct", P, Xtr), np.einsum("cd,ndt->nct", P, Xte)
        p = np.full(te.sum(), -1)
        p[kte] = decoder(folds.bin_time(Xtr[ktr], SFREQ), y[tr][ktr], folds.bin_time(Xte[kte], SFREQ))
        pred[te] = p
    return pred


def score(y, pred):
    ok = (pred >= 0) & (y >= 0)
    return balanced_accuracy_score(y[ok], pred[ok])


def discriminant_projector(win, y):
    """Projector that removes the object-discriminative spatial subspace of another step."""
    def fit(prep, tr, Xs, ys):
        Xw, kw = prep.transform(win[tr])
        Xw, yw = Xw[kw].mean(-1), y[tr][kw]
        means = np.stack([Xw[yw == c].mean(0) for c in np.unique(yw)])
        Sb = np.cov(means.T)
        Sw = np.cov((Xw - means[np.searchsorted(np.unique(yw), yw)]).T)
        Sw += 1e-3 * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
        _, V = eigh(Sb, Sw)
        Q, _ = np.linalg.qr(np.linalg.inv(V).T[:, -N_REMOVE:])  # activation patterns of the top filters
        return np.eye(len(Q)) - Q @ Q.T
    return fit


def articulation_projector(overt):
    def fit(prep, tr, Xs, ys):
        Xo, ko = prep.transform(overt[tr])
        return ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs).projector
    return fit


def articulation_components(overt):
    """C4: only the articulation components (the strongest one if none pass the threshold)."""
    def fit(prep, tr, Xs, ys):
        Xo, ko = prep.transform(overt[tr])
        asp = ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs)
        return (asp.filters if asp.k else V._top_filter(Xo[ko], Xs)).T
    return fit


def checks(path, decoder="latency"):
    global DECODER
    DECODER = decoder
    d = folds.load(path)
    y, block = d["y"] - d["y"].min(), d["block"]
    win = {n: folds.window(d["X"], d["times"], n) for n in ("picture", "action", "silent", "overt")}
    s, rng = win["silent"], np.random.RandomState(0)
    pre = cut(d, -0.5, 0.0)
    # one 0.5 s window, a single latency
    short = (lambda a, b, c: L.latency_fold(a, b, c, win=5)) if decoder == "latency" else S.lda_fold
    preds = {"silent": lobo(s, s, y, block),
             "c1_prestimulus": lobo(pre, pre, y, block, short),
             "c2_picture_to_silent": lobo(win["picture"], s, y, block),
             "c2_action_to_silent": lobo(win["action"], s, y, block),
             "c2_silent_to_picture": lobo(s, win["picture"], y, block),
             "c4_overt_to_silent": lobo(win["overt"], s, y, block),
             "c4_articulation_removed": lobo(s, s, y, block, transform=articulation_projector(win["overt"])),
             "c4_articulation_only": lobo(s, s, y, block, transform=articulation_components(win["overt"])),
             "remove_picture": lobo(s, s, y, block, transform=discriminant_projector(win["picture"], y)),
             "remove_action": lobo(s, s, y, block, transform=discriminant_projector(win["action"], y))}
    g = V.gaussian_like(s, rng)
    preds["c3_gaussian"] = lobo(g, g, y, block)
    ph = V.phase_randomise(s, rng)
    preds["c3_phase_random"] = lobo(ph, ph, y, block)
    for t0 in np.arange(0.0, 7.01, 0.5) if decoder == "latency" else []:  # time course, fixed 1 s window
        w = cut(d, t0, t0 + 1.0)
        preds[f"course_{t0:.1f}"] = lobo(w, w, y, block, S.lda_fold)
    for k, v in preds.items():
        np.save(PREDS / f"checks_{decoder}_{k}_{path.stem}.npy", v)
    rows = {k: score(y, v) for k, v in preds.items()}

    # trial order: objects rarely repeat on consecutive trials, so the previous object is informative
    prev = np.full(len(y), -1)
    same = block[1:] == block[:-1]
    prev[1:][same] = y[:-1][same]
    pred = preds["silent"]
    ok = (pred >= 0) & (prev >= 0)
    rows.update(order_repeat_rate=np.mean(y[prev >= 0] == prev[prev >= 0]),
                order_pred_is_previous=np.mean(pred[ok] == prev[ok]),
                order_previous_decoded_silent=score(prev, lobo(s, s, prev, block)),
                order_previous_decoded_prestimulus=score(prev, lobo(pre, pre, prev, block, short)))
    return dict(participant=path.stem, **rows)


def summarise(epochs, df, decoder):
    """Group statistics of every condition with the paper's test (stats.py): the same within-block,
    order-restricted label permutations for every condition, fixed- and random-effects p."""
    import stats
    P = stats.Participants(epochs)
    out = []
    for cond in [c for c in df.columns if c != "participant" and not c.startswith("order_")]:
        res = P.test({sub: [str(PREDS / f"checks_{decoder}_{cond}_{sub}.npy")] for sub in P.data})
        row, _, _ = stats.summarise(cond, res)
        out.append(dict(condition=cond, mean=row["mean"] / 100, p_group_perm=row["p_group_perm"],
                        p_random=row["p_random"], p_wilcoxon=row["p_chance"]))
    return pd.DataFrame(out)


def perm_null(path, n_perm, out_dir):
    """Whole-pipeline nulls, without and with the articulation projection, which ignores the labels.
    Saved per participant and resumed, as permutations of one participant take about an hour."""
    out = out_dir / f"{path.stem}.npz"
    d = folds.load(path)
    y, block = d["y"] - d["y"].min(), d["block"]
    s = folds.window(d["X"], d["times"], "silent")
    art = articulation_projector(folds.window(d["X"], d["times"], "overt"))
    cache = {}

    def cached(prep, tr, Xs, ys):
        key = tr.tobytes()
        if key not in cache:
            cache[key] = art(prep, tr, Xs, ys)
        return cache[key]

    real = {"silent": lobo(s, s, y, block), "articulation_removed": lobo(s, s, y, block, transform=cached)}
    null = {k: [] for k in real}
    if out.exists():
        saved = np.load(out)
        null = {k: list(saved[k]) for k in real}
    for i in range(len(null["silent"]), n_perm):
        rng = np.random.RandomState(1000 + i)
        yp = y.copy()
        for b in np.unique(block):
            idx = np.flatnonzero(block == b)
            yp[idx] = y[rng.permutation(idx)]
        null["silent"].append(score(yp, lobo(s, s, yp, block)))
        null["articulation_removed"].append(score(yp, lobo(s, s, yp, block, transform=cached)))
        np.savez(out, real_silent=score(y, real["silent"]), real_articulation_removed=score(y, real["articulation_removed"]), **null)


PREDS = Path(os.environ.get("CI_PREDS", "results/preds"))  # CI_PREDS: e.g. for the causal-filter epochs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/latency_checks.csv"))
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--n-perm", type=int, default=0, help="whole-pipeline permutations per participant")
    ap.add_argument("--subject", help="run the permutations of one participant")
    ap.add_argument("--decoder", choices=list(DECODERS), default="latency",
                    help="lda: the same checks for the fixed-window shrinkage LDA, with p-values")
    a = ap.parse_args()
    paths = sorted(a.epochs.glob("sub-*.npz"))
    if a.n_perm:  # one process per participant: --subject; then --summary once all are saved
        out_dir = a.out.with_name(a.out.stem + "_null")
        out_dir.mkdir(exist_ok=True)
        if a.subject:
            perm_null(a.epochs / f"sub-{a.subject}.npz", a.n_perm, out_dir)
            return
        res = [np.load(out_dir / f"{p.stem}.npz") for p in paths]
        rows = []
        for k in ("silent", "articulation_removed"):
            obs = np.array([r["real_" + k] for r in res])
            g = np.mean([r[k][:a.n_perm] for r in res], axis=0)
            pv = (1 + (g >= obs.mean()).sum()) / (1 + a.n_perm)
            rows.append(dict(analysis=k, accuracy=obs.mean(), null_mean=g.mean(), null_max=g.max(), p_pipeline=pv,
                             p_wilcoxon=wilcoxon(obs - 1 / 6, alternative="greater").pvalue, n_perm=a.n_perm))
            print(rows[-1], flush=True)
        diff = np.array([float(r["real_silent"] - r["real_articulation_removed"]) for r in res])
        print("silent minus articulation removed, paired Wilcoxon p =", wilcoxon(diff).pvalue, diff.round(3).tolist(), flush=True)
        pd.DataFrame(rows).to_csv(a.out.with_name(a.out.stem + "_null.csv"), index=False)
        return
    df = pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(checks)(p, a.decoder) for p in paths))
    df.to_csv(a.out, index=False)
    summ = summarise(a.epochs, df, a.decoder)
    summ.to_csv(a.out.with_name(a.out.stem + "_summary.csv"), index=False)
    print(summ.round(4).to_string(index=False))
    print((100 * df.filter(like="order_").mean()).round(1).to_string(), flush=True)


if __name__ == "__main__":
    main()
