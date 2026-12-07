"""Specificity of the decision rule: do checks C2-C4 let a genuine, non-artefactual code through?

The checks were shown to flag planted confounds; here they are run on planted codes that are not
confounds. In each realisation a class-specific code is added to every silent-naming trial (not to
the picture, action, or overt window) and the silent window is decoded with shrinkage LDA,
leave-one-block-out, preprocessing fitted on training blocks:
  evoked      a 3 Hz burst (Gaussian envelope, SD 150 ms) with a class-specific phase, trial-wise
              amplitude (SD 50%) and latency jitter (+-50 ms), on a random spatial pattern
              orthogonal to the participant's articulation patterns
  evoked_art  the same code on the strongest articulation pattern (a speech-motor-like code)
  induced     13-30 Hz noise with random phase whose amplitude depends on the class (0.5-1.5),
              on a random pattern; decoded from log band power (13-30 Hz) per sensor
Checks per realisation, as in the paper: C2 picture->silent transfer; C3 Gaussian surrogate and
phase-randomised surrogate (one draw each); C4 articulation components only (strongest one if none
passes) and overt->silent transfer. C1 is unaffected because nothing is planted before the picture.
Group test: mean accuracy against the participants' within-block permutation nulls (1000). A code
is "detected" at p < .05 and "attributed" if, in addition, no check is above chance (p < .05).

    python code/specificity.py derivatives/epochs --out results/specificity.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import articulation as ar
import folds
import stats
import validity_checks as V

SF = 200.0
N_REAL = 5
N_PERM = 1000
N_RANDOM = 5  # random spatial components per realisation (revised C4)
CODES = {"evoked": [1.0], "evoked_art": [1.0], "induced": [0.5]}  # each about 21-25% for one participant
SOS = butter(4, (13, 30), btype="band", fs=SF, output="sos")


def lda(Ftr, ytr, Fte):
    clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return clf.fit(Ftr.reshape(len(Ftr), -1), ytr).predict(Fte.reshape(len(Fte), -1))


def evoked_feat(X):
    return folds.bin_time(X, SF)


def power_feat(X):
    return np.log(np.mean(sosfiltfilt(SOS, X, axis=-1) ** 2, axis=-1) + 1e-12)


def lobo(src, dst, y, block, feat, transform=None):
    pred = np.full(len(y), -1)
    for b in np.unique(block):
        tr, te = block != b, block == b
        prep = folds.FoldPrep().fit(src[tr])
        Xtr, ktr = prep.transform(src[tr])
        Xte, kte = prep.transform(dst[te])
        if transform is not None:
            P = transform(prep, tr)
            Xtr, Xte = np.einsum("cd,ndt->nct", P, Xtr), np.einsum("cd,ndt->nct", P, Xte)
        p = np.full(te.sum(), -1)
        p[kte] = lda(feat(Xtr[ktr]), y[tr][ktr], feat(Xte[kte]))
        pred[te] = p
    return pred


def plant(s, y, kind, alpha, pattern, sigma, rng):
    """Add the code along pattern (sensor units per unit of the scaled space); sigma is the SD of
    the data along the unit pattern in the scaled space."""
    n, _, T = s.shape
    t = np.arange(T) / SF
    if kind == "induced":
        noise = sosfiltfilt(SOS, rng.standard_normal((n, T)), axis=-1)
        noise /= noise.std()
        gain = 0.5 + y / 5.0  # classes 0-5 -> 0.5-1.5
        wave = alpha * sigma * gain[:, None] * noise
    else:
        phase = rng.uniform(0, 2 * np.pi, 6)
        lat = 0.6 + rng.uniform(-0.05, 0.05, n)
        amp = np.clip(1 + 0.5 * rng.standard_normal(n), 0, None)
        env = np.exp(-0.5 * ((t[None] - lat[:, None]) / 0.15) ** 2)
        wave = alpha * sigma * amp[:, None] * env * np.sin(2 * np.pi * 3 * (t[None] - lat[:, None]) + phase[y][:, None])
    return (s + pattern[None, :, None] * wave[:, None, :]).astype(np.float32)


def one(path, kind, alpha, r):
    d = folds.load(path)
    y, block = d["y"] - d["y"].min(), d["block"]
    w = {k: folds.window(d["X"], d["times"], k) for k in ("picture", "silent", "overt")}
    rng = np.random.RandomState(10_000 * r + int(path.stem[-4:]))
    # articulation patterns in the scaled space of good channels, mapped back to sensor units
    prep = folds.FoldPrep().fit(w["silent"])
    _, W = ar._geig(ar._mean_cov(prep.transform(w["overt"])[0]), ar._mean_cov(prep.transform(w["silent"])[0]))
    A = np.linalg.pinv(W).T[:, :3]  # activation patterns of the three strongest components
    if kind == "evoked_art":
        p_scaled = A[:, 0]
    else:
        v = rng.standard_normal(len(A))
        q, _ = np.linalg.qr(A)
        p_scaled = v - q @ (q.T @ v)
    p_scaled /= np.linalg.norm(p_scaled)
    pattern = np.zeros(w["silent"].shape[1])
    pattern[prep.good] = p_scaled * prep.scale.ravel()
    sigma = np.std(np.einsum("c,nct->nt", p_scaled, prep.transform(w["silent"])[0]))
    s = plant(w["silent"], y, kind, alpha, pattern, sigma, rng)
    feat = power_feat if kind == "induced" else evoked_feat

    cache = {}

    def subspace(prep, tr):
        key = hash(tr.tobytes())
        if key not in cache:
            Xo, ko = prep.transform(w["overt"][tr])
            Xs, ks = prep.transform(s[tr])
            a = ar.ArticulationSubspace(n_perm=100).fit(Xo[ko], Xs[ks])
            cache[key] = (a.filters if a.k else V._top_filter(Xo[ko], Xs[ks])).T
        return cache[key]

    def artic_only(prep, tr):
        return subspace(prep, tr)

    def random_only(i):
        def fit(prep, tr):
            F = subspace(prep, tr)
            q, _ = np.linalg.qr(np.random.RandomState(i * 7919 + hash(tr.tobytes()) % 7919)
                                .standard_normal((F.shape[1], F.shape[0])))
            return q.T
        return fit

    preds = {"silent": lobo(s, s, y, block, feat),
             "c2_picture": lobo(w["picture"], s, y, block, feat),
             "c3_gauss": lobo(*(2 * [V.gaussian_like(s, rng)]), y, block, feat),
             "c3_phase": lobo(*(2 * [V.phase_randomise(s, rng)]), y, block, feat),
             "c4_artic_only": lobo(s, s, y, block, feat, transform=artic_only),
             "c4_overt": lobo(w["overt"], s, y, block, feat)}
    for i in range(N_RANDOM):
        preds[f"c4_random_d{i}"] = lobo(s, s, y, block, feat, transform=random_only(i))
    Y = stats.permuted_labels(y, block, int(path.stem[-4:]), n=N_PERM)
    out = []
    for k, p in preds.items():
        ok = p >= 0
        out.append(dict(participant=path.stem, kind=kind, alpha=alpha, real=r, condition=k,
                        acc=stats.balanced_acc(y[None, ok], p[ok])[0],
                        null=stats.balanced_acc(Y[:, ok], p[ok])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/specificity.csv"))
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    paths = sorted(a.epochs.glob("sub-*.npz"))
    jobs = [(p, k, al, r) for k, als in CODES.items() for al in als for r in range(N_REAL) for p in paths]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(*j) for j in jobs)
    rows = [x for r in res for x in r]
    df = pd.DataFrame(rows)
    # group test per realisation and condition
    g = []
    for (kind, alpha, r, cond), sub in df.groupby(["kind", "alpha", "real", "condition"]):
        acc = sub.acc.mean()
        gnull = np.mean(np.stack(sub.null.values), axis=0)
        g.append(dict(kind=kind, alpha=alpha, real=r, condition=cond, acc=100 * acc,
                      p=(1 + np.sum(gnull >= acc)) / (1 + N_PERM)))
    g = pd.DataFrame(g)
    g.to_csv(a.out, index=False)
    wide = g.pivot_table(index=["kind", "alpha", "real"], columns="condition", values="p")
    accw = g.pivot_table(index=["kind", "alpha", "real"], columns="condition", values="acc")
    rnd = [c for c in accw.columns if c.startswith("c4_random")]
    # revised C4: articulation components flag only if above chance and above every random draw
    wide["c4_artic_vs_random"] = np.where((wide.c4_artic_only < 0.05) &
                                          (accw.c4_artic_only > accw[rnd].max(axis=1)), 0.0, 1.0)
    wide = wide.drop(columns=[c for c in wide.columns if c.startswith("c4_random")])
    checks = [c for c in wide.columns if c not in ("silent", "c3_phase", "c4_artic_only")]
    wide["detected"] = wide.silent < 0.05
    wide["attributed"] = wide.detected & (wide[checks] >= 0.05).all(axis=1)
    summ = wide.groupby(["kind", "alpha"]).agg(
        detected=("detected", "mean"), attributed=("attributed", "mean"),
        **{f"flag_{c}": (c, lambda x: np.mean(x < 0.05)) for c in checks})
    acc = g[g.condition == "silent"].groupby(["kind", "alpha"]).acc.mean().rename("silent_acc")
    summ = summ.join(acc)
    summ.to_csv(a.out.with_name(a.out.stem + "_summary.csv"))
    print(summ.round(2).to_string())


if __name__ == "__main__":
    main()
