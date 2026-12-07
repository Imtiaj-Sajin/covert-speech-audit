"""Re-implementation of Saha, Abdul-Mageed & Fels (2019), "SPEAK YOUR MIND!" (arXiv 1904.05746),
on KaraOne imagined speech, under three evaluations.

Pipeline (Sec. 2, Table 1): per-trial channel covariance (61 x 61, imagined window 0-5 s) ->
  CNN (conv 32, 64 3x3; dense 64, 128; dropout .25/.5; Adam lr .001, 50 epochs)  -> 1024 features
  TCNN on the flattened lower triangle (1891; WaveNet-style, 6 gated dilated causal layers,
       kernel 5, dilation 2^i; Adam lr .002, 50 epochs)                             -> 1891 features
  fused 2915 -> deep autoencoder (E 1024-512-128, D 128-512-1024, MSE, Adam .001, 200 epochs)
  -> 128-d latent -> XGBoost (depth 10, up to 5000 trees, lr .1, lambda .3, subsample .8, colsample .4).
Targets: 'direct' = 11-way tokens from covariance (paper "Our model", 28.08%);
         'phono'  = six binary phonological tasks (paper avg of 5 = 84.27%) and phase two
                    (stacked 6 x 128 latents -> same CNN/TCNN/DAE/XGB -> 11-way; paper 53.36%).
Evaluations:
  A  pooled random 80/10/10 trial split over all 14 participants (paper), seeds 0-4
  B  held-out contiguous block: fold b tests block b of every participant (block = b-th run of
     consecutive trials within each of the two sections), trains on the remaining blocks of all
     participants; dev = random 10% of all trials drawn from the training pool
  C  leave one participant out (paper Table 4); dev = random 10% of all trials from the other 13
Also a sanity baseline: OAS covariance -> Riemannian tangent space -> logistic regression (C picked on dev).

    python code/repro_saha2019.py E:/ci_data/karaone_deriv/karaone --evals A B C --stages direct lr phono
Resumable: (eval, split, stage) already present in the predictions file are skipped.
"""
import argparse
import os
import time
from pathlib import Path

import sys

_thr = sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "4"
os.environ["OMP_NUM_THREADS"] = _thr  # cap: at most 4 threads in total across our processes
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

torch.set_num_threads(int(_thr))
DEV = torch.device("cpu")

# phonological classes, src/getClasses.m of KaraOne: [C/V (consonant present), nasal, bilabial, iy, uw]
# plus voiced (paper's sixth task; our guess: voiced = vowel-initial or voiced-onset prompt)
PHON = {"/iy/": [0, 0, 0, 1, 0, 1], "/uw/": [0, 0, 0, 0, 1, 1], "/m/": [1, 1, 1, 0, 0, 1],
        "/n/": [1, 1, 0, 0, 0, 1], "/piy/": [1, 0, 1, 1, 0, 0], "/tiy/": [1, 0, 0, 1, 0, 0],
        "/diy/": [1, 0, 0, 1, 0, 1], "gnaw": [1, 1, 0, 0, 0, 1], "knew": [1, 1, 0, 0, 0, 1],
        "pat": [1, 0, 1, 0, 0, 0], "pot": [1, 0, 1, 0, 0, 0]}
TASKS = ["CV", "nasal", "bilabial", "iy", "uw", "voiced"]
WIN = (0.0, 5.0)
DROP_CH = "CB2"  # 62 -> 61 channels (paper: 61 x 61); which channel they dropped is not stated


# ----------------------------------------------------------------------------- data
def load(data):
    C, Y, S, B, SEC = [], [], [], [], []
    for p in sorted(Path(data).glob("sub-*.npz")):
        d = np.load(p)
        keep = np.array([c != DROP_CH for c in d["ch_names"]])
        sel = (d["times"] >= WIN[0] - 1e-9) & (d["times"] < WIN[1] - 1e-9)
        X = d["X"][:, keep][:, :, sel].astype(np.float64)
        X = X - X.mean(-1, keepdims=True)
        C.append(np.einsum("nct,ndt->ncd", X, X) / (X.shape[-1] - 1))
        names = d["labels"][d["y"]]
        Y.append(np.array([LABELS.index(n) for n in names]))
        S.append(np.full(len(names), p.stem.replace("sub-", "")))
        B.append(d["block"])
        SEC.append(np.array([not n.startswith("/") for n in names], int))
    return np.concatenate(C), np.concatenate(Y), np.concatenate(S), np.concatenate(B), np.concatenate(SEC)


LABELS = ["/diy/", "/iy/", "/m/", "/n/", "/piy/", "/tiy/", "/uw/", "gnaw", "knew", "pat", "pot"]


def splits(kind, subj, block, seed_list):
    n = len(subj)
    out = []
    if kind == "A":
        for s in seed_list:
            perm = np.random.RandomState(s).permutation(n)
            ntr, ndv = int(round(0.8 * n)), int(round(0.1 * n))
            out.append((f"seed{s}", perm[:ntr], perm[ntr:ntr + ndv], perm[ntr + ndv:]))
    elif kind == "B":
        for b in np.unique(block):
            te = np.flatnonzero(block == b)
            pool = np.random.RandomState(100 + b).permutation(np.flatnonzero(block != b))
            ndv = int(round(0.1 * n))
            out.append((f"block{b}", pool[ndv:], pool[:ndv], te))
    elif kind == "C":
        for k, s in enumerate(np.unique(subj)):
            te = np.flatnonzero(subj == s)
            pool = np.random.RandomState(200 + k).permutation(np.flatnonzero(subj != s))
            ndv = int(round(0.1 * n))
            out.append((f"loso-{s}", pool[ndv:], pool[:ndv], te))
    return out


# ----------------------------------------------------------------------------- models
class CNN(nn.Module):
    def __init__(self, ncls, pool=True):
        super().__init__()
        pad = 0 if pool else 1
        self.c1 = nn.Conv2d(1, 32, 3, padding=pad)
        self.c2 = nn.Conv2d(32, 64, 3, padding=pad)
        self.pool = pool
        self.ap = nn.AdaptiveAvgPool2d((4, 4))  # -> 64 x 4 x 4 = 1024 features (paper: 1,024 CNN features)
        self.d0 = nn.Dropout(0.25)
        self.f1 = nn.Linear(1024, 64)
        self.f2 = nn.Linear(64, 128)
        self.d1 = nn.Dropout(0.5)
        self.out = nn.Linear(128, ncls)

    def features(self, x):
        x = Fn.relu(self.c1(x[:, None]))
        if self.pool:
            x = Fn.max_pool2d(x, 2)
        x = Fn.relu(self.c2(x))
        if self.pool:
            x = Fn.max_pool2d(x, 2)
        return self.ap(x).flatten(1)

    def forward(self, x):
        h = self.d0(self.features(x))
        h = Fn.relu(self.f2(Fn.relu(self.f1(h))))
        return self.out(self.d1(h))


class TCNN(nn.Module):
    """WaveNet-style: 6 gated (tanh * sigmoid) dilated causal conv layers, kernel 5, dilation 2^i,
    residual + skip connections, ReLU-1x1-ReLU-1x1 to one output per position (= length-L features)."""

    def __init__(self, L, ncls, R=16, S=16, layers=6, k=5):
        super().__init__()
        self.k = k
        self.inp = nn.Conv1d(1, R, 1)
        self.dil = nn.ModuleList([nn.Conv1d(R, 2 * R, k, dilation=2 ** i) for i in range(layers)])
        self.res = nn.ModuleList([nn.Conv1d(R, R, 1) for _ in range(layers)])
        self.skip = nn.ModuleList([nn.Conv1d(R, S, 1) for _ in range(layers)])
        self.p1 = nn.Conv1d(S, S, 1)
        self.p2 = nn.Conv1d(S, 1, 1)
        self.d0 = nn.Dropout(0.25)
        self.f1 = nn.Linear(L, 128)
        self.d1 = nn.Dropout(0.5)
        self.out = nn.Linear(128, ncls)

    def features(self, x):
        h = self.inp(x[:, None])
        sk = 0
        for i, (dc, rc, sc) in enumerate(zip(self.dil, self.res, self.skip)):
            z = dc(Fn.pad(h, ((self.k - 1) * 2 ** i, 0)))
            a, g = z.chunk(2, 1)
            z = torch.tanh(a) * torch.sigmoid(g)
            sk = sk + sc(z)
            h = h + rc(z)
        return self.p2(Fn.relu(self.p1(Fn.relu(sk)))).squeeze(1)

    def forward(self, x):
        h = self.d0(self.features(x))
        return self.out(self.d1(Fn.relu(self.f1(h))))


class DAE(nn.Module):
    def __init__(self, D, lat=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 1024), nn.ReLU(), nn.Dropout(0.25), nn.Linear(1024, 512), nn.ReLU(),
                                 nn.Dropout(0.25), nn.Linear(512, lat), nn.Sigmoid())
        self.dec = nn.Sequential(nn.Linear(lat, 512), nn.Sigmoid(), nn.Dropout(0.25), nn.Linear(512, 1024), nn.ReLU(),
                                 nn.Linear(1024, D), nn.Tanh())

    def forward(self, x):
        return self.dec(self.enc(x))


def batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n, bs)]


@torch.no_grad()
def apply(fn, X, bs=256):
    return torch.cat([fn(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def train_clf(model, X, y, tr, dv, lr, epochs, seed, bs=32, final=False):
    """Adam on cross-entropy; the epoch with the best dev accuracy is kept (paper: dev set for selection)."""
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr])
    best, state, best_ep = -1, None, -1
    for ep in range(epochs):
        model.train()
        for b in batches(len(tr), bs, rng):
            opt.zero_grad()
            Fn.cross_entropy(model(Xtr[b]), ytr[b]).backward()
            opt.step()
        model.eval()
        acc = (apply(model, X[dv]).argmax(1) == y[dv]).mean()
        if acc > best:
            best, best_ep, state = acc, ep, {k: v.clone() for k, v in model.state_dict().items()}
    # both the best-dev-epoch weights (R) and the last-epoch weights (P2) are kept
    model.states = dict(best=state, last={k: v.clone() for k, v in model.state_dict().items()})
    model.ep_best = best_ep
    model.eval()
    if final:
        model.load_state_dict(model.states["last"])
        return epochs - 1, acc
    model.load_state_dict(state)
    return best_ep, best


def train_dae(F, tr, dv, seed, epochs=200, lr=1e-3, bs=64, final=False):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    m = DAE(F.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xtr = torch.from_numpy(F[tr])
    Xdv = torch.from_numpy(F[dv])
    best, state, best_ep = np.inf, None, -1
    for ep in range(epochs):
        m.train()
        for b in batches(len(tr), bs, rng):
            opt.zero_grad()
            Fn.mse_loss(m(Xtr[b]), Xtr[b]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            l = Fn.mse_loss(m(Xdv), Xdv).item()
        if l < best or final:
            best, best_ep, state = l, ep, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state)
    m.eval()
    return m, best_ep


def run_xgb(Z, y, ncls, tr, dv, seed, n_trees, patience):
    import xgboost as xgb
    kw = dict(max_depth=10, n_estimators=n_trees, learning_rate=0.1, reg_lambda=0.3, subsample=0.8,
              colsample_bytree=0.4, n_jobs=int(_thr), tree_method="hist", random_state=seed,
              objective="binary:logistic" if ncls == 2 else "multi:softprob",
              eval_metric="error" if ncls == 2 else "merror")
    if patience:
        kw["early_stopping_rounds"] = patience
    clf = xgb.XGBClassifier(**kw)
    clf.fit(Z[tr], y[tr], eval_set=[(Z[dv], y[dv])], verbose=False)
    return clf


def standardize(A, tr):
    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-8
    return ((A - mu) / sd).astype(np.float32)


def pipeline(img, seq, y, ncls, tr, dv, te, seed, a, pool=True, log=print):
    """img (n,H,W), seq (n,L), standardized on train. Returns latent Z (n,128) and test predictions."""
    t0 = time.time()
    torch.manual_seed(seed)
    cnn = CNN(ncls, pool)
    ep_c, dacc_c = train_clf(cnn, img, y, tr, dv, 1e-3, a.epochs_cnn, seed, final=a.final_epoch)
    torch.manual_seed(seed)
    tcnn = TCNN(seq.shape[1], ncls, R=a.tcnn_ch, S=a.tcnn_ch)
    ep_t, dacc_t = train_clf(tcnn, seq, y, tr, dv, 2e-3, a.epochs_tcnn, seed, final=a.final_epoch)
    Z, preds, info = _tail(cnn, tcnn, img, seq, y, ncls, tr, dv, te, seed, a, a.final_epoch)
    info.update(ep_cnn=ep_c, dev_cnn=dacc_c, ep_tcnn=ep_t, dev_tcnn=dacc_t, t_nets=time.time() - t0 - info["t_tail"])
    return Z, preds, info


def _tail(cnn, tcnn, img, seq, y, ncls, tr, dv, te, seed, a, final):
    """Fused CNN (1024) + TCNN (L) features -> DAE -> 128-d latent -> XGBoost."""
    t1 = time.time()
    F = np.concatenate([apply(cnn.features, img), apply(tcnn.features, seq)], 1)
    lo, hi = F[tr].min(0), F[tr].max(0)
    F = np.clip(2 * (F - lo) / (hi - lo + 1e-8) - 1, -1, 1).astype(np.float32)  # tanh output range
    dae, ep_d = train_dae(F, tr, dv, seed, epochs=a.epochs_dae, bs=a.dae_bs, final=final)
    t2 = time.time()
    Z = apply(dae.enc, F)
    clf = run_xgb(Z, y, ncls, tr, dv, seed, a.trees, a.patience)
    pred = clf.predict(Z[te])
    t3 = time.time()
    info = dict(ep_dae=ep_d, xgb_trees=getattr(clf, "best_iteration", a.trees), t_dae=t2 - t1, t_xgb=t3 - t2,
                t_tail=t3 - t1)
    preds = dict(full=pred, cnn=apply(cnn, img[te]).argmax(1), tcnn=apply(tcnn, seq[te]).argmax(1))
    return Z, preds, info


def pipeline_dual(img, seq, y, ncls, tr, dv, te, seed, a, pool=True, variants=("best", "last")):
    """CNN and TCNN trained once; the tail (DAE, XGBoost) is run for the best-dev-epoch weights ('best',
    authors' rule) and/or the last-epoch weights ('last', P2). Returns {variant: (Z, preds, info)}."""
    t0 = time.time()
    torch.manual_seed(seed)
    cnn = CNN(ncls, pool)
    _, dacc_c = train_clf(cnn, img, y, tr, dv, 1e-3, a.epochs_cnn, seed)
    torch.manual_seed(seed)
    tcnn = TCNN(seq.shape[1], ncls, R=a.tcnn_ch, S=a.tcnn_ch)
    _, dacc_t = train_clf(tcnn, seq, y, tr, dv, 2e-3, a.epochs_tcnn, seed)
    t_nets = time.time() - t0
    out = {}
    for v in variants:
        cnn.load_state_dict(cnn.states[v]); tcnn.load_state_dict(tcnn.states[v])
        cnn.eval(); tcnn.eval()
        Z, preds, info = _tail(cnn, tcnn, img, seq, y, ncls, tr, dv, te, seed, a, final=(v == "last"))
        info.update(ep_cnn=cnn.ep_best if v == "best" else a.epochs_cnn - 1,
                    ep_tcnn=tcnn.ep_best if v == "best" else a.epochs_tcnn - 1, dev_cnn_best=dacc_c,
                    dev_tcnn_best=dacc_t, t_nets=t_nets)
        out[v] = (Z, preds, info)
    return out


def lr_baseline(C, y, tr, dv, te):
    from pyriemann.tangentspace import TangentSpace
    from pyriemann.estimation import Shrinkage
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Cr = Shrinkage(shrinkage=1e-3).fit_transform(C / np.trace(C, axis1=1, axis2=2)[:, None, None])
    ts = TangentSpace(metric="riemann").fit(Cr[tr])
    T = ts.transform(Cr)
    sc = StandardScaler().fit(T[tr])
    T = sc.transform(T)
    best = None
    m = LogisticRegression(C=1e-3, max_iter=300, tol=1e-3, warm_start=True)  # warm-started C path
    for c in [1e-3, 1e-2, 1e-1, 1.0]:
        m.set_params(C=c).fit(T[tr], y[tr])
        acc = (m.predict(T[dv]) == y[dv]).mean()
        if best is None or acc > best[0]:
            best = (acc, c, m.predict(T[te]))
    return best[2], best[1]


# ----------------------------------------------------------------------------- summary
def summarize(out, tag=""):
    """saha2019_splits.csv: accuracy per split (the paper's metric is pooled test accuracy of one split).
    saha2019_summary.csv: per (eval, model, target): split mean/SD, and participant level (each
    participant's accuracy over all of its test trials in that evaluation), mean, t 95% CI, chance."""
    from scipy import stats
    from sklearn.metrics import balanced_accuracy_score
    # saha2019_dl_*: aborted first attempt (XGBoost early stopping on dev stopped after 1 tree); not used
    P = pd.concat([pd.read_csv(f) for f in sorted(out.glob("saha2019*_preds.csv")) if f.name != "saha2019_dl_preds.csv"])
    P["ok"] = (P.y == P.pred).astype(float)
    keys = ["eval", "stage", "model", "target"]
    srows = []
    for k, d in P.groupby(keys + ["split"]):
        srows.append(dict(zip(keys + ["split"], k), acc=d.ok.mean(), bacc=balanced_accuracy_score(d.y, d.pred),
                          n=len(d)))
    S = pd.DataFrame(srows)
    S.to_csv(out / f"saha2019{tag}_splits.csv", index=False)
    rows = []
    for k, d in P.groupby(keys):
        pp = pd.DataFrame([dict(subject=s_, acc=g.ok.mean(), bacc=balanced_accuracy_score(g.y, g.pred))
                           for s_, g in d.groupby("subject")]).set_index("subject")
        s = S[(S[keys] == pd.Series(k, index=keys)).all(1)]
        binary = k[3] not in ("token", "token_phase2")
        chance = max(d.y.mean(), 1 - d.y.mean()) if binary else 1 / 11
        cb = 1 / (2 if binary else 11)
        tq = stats.t.ppf(0.975, len(pp) - 1)
        m, h = pp.acc.mean(), tq * pp.acc.std(ddof=1) / np.sqrt(len(pp))
        mb, hb = pp.bacc.mean(), tq * pp.bacc.std(ddof=1) / np.sqrt(len(pp))
        rows.append(dict(zip(keys, k), n_splits=len(s), split_acc_mean=100 * s.acc.mean(),
                         split_acc_sd=100 * s.acc.std(ddof=1) if len(s) > 1 else np.nan,
                         split_accs=" ".join(f"{100 * x:.1f}" for x in s.acc),
                         n_participants=len(pp), part_acc_mean=100 * m, part_acc_ci_lo=100 * (m - h),
                         part_acc_ci_hi=100 * (m + h), chance_acc=100 * chance,
                         part_bacc_mean=100 * mb, part_bacc_ci_lo=100 * (mb - hb), part_bacc_ci_hi=100 * (mb + hb),
                         chance_bacc=100 * cb,
                         p_wilcoxon_bacc_gt_chance=stats.wilcoxon(pp.bacc - cb, alternative="greater").pvalue,
                         per_participant_acc=" ".join(f"{s_}:{100 * v:.0f}" for s_, v in pp.acc.items())))
    R = pd.DataFrame(rows)
    R.to_csv(out / f"saha2019{tag}_summary.csv", index=False)
    # figure table (code/make_repro_figure.py, claim 5): one metric, the 11-way token accuracy of the paper's
    # headline number; R = authors' rule (eval A, pooled random 80/10/10, one row per seed),
    # P3 = held-out contiguous block (eval B, pooled over all test trials of the fold, one row per fold)
    # P2 = eval <A>_final (same splits, last epoch, no dev selection); P3 = eval B, also per participant (each
    # participant's accuracy over its trials in the 5 held-out blocks). Two-phase rows (paper's 53.36%) go to
    # results/repro/saha2019.csv; direct rows (paper's 28.08%) to the detail folder, because
    # code/make_repro_figure.py allows one metric per claim across results/repro/*.csv.
    prot = {"A": "R", "A_final": "P2", "B": "P3"}
    for stage, target, metric, path in [("phono", "token_phase2", "acc_11way_twophase", out.parent / "saha2019.csv"),
                                        ("direct", "token", "acc_11way_direct", out / "saha2019_fig_direct.csv")]:
        fig = S[(S.model == "full") & (S.stage == stage) & (S.target == target) & S["eval"].isin(list(prot))]
        if not len(fig) or tag:
            continue
        F1 = pd.DataFrame(dict(claim="5", participant="pooled", protocol=fig["eval"].map(prot).values,
                               acc=fig.acc.values, metric=metric, split=fig.split.values))
        b = P[(P["eval"] == "B") & (P.model == "full") & (P.stage == stage) & (P.target == target)]
        F2 = b.groupby("subject").ok.mean().rename("acc").reset_index().rename(columns={"subject": "participant"})
        F2 = F2.assign(claim="5", protocol="P3", metric=metric, split="all_blocks")
        pd.concat([F1, F2[F1.columns]]).to_csv(path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(R.drop(columns=["per_participant_acc", "split_accs"]).round(2).to_string(index=False))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--evals", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--stages", nargs="+", default=["direct", "lr", "phono"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these split names")
    ap.add_argument("--tcnn-ch", type=int, default=16)
    ap.add_argument("--epochs-cnn", type=int, default=50)
    ap.add_argument("--epochs-tcnn", type=int, default=50)
    ap.add_argument("--epochs-dae", type=int, default=200)
    ap.add_argument("--dae-bs", type=int, default=64)
    ap.add_argument("--final-epoch", action="store_true",
                    help="P2: keep the last epoch of CNN/TCNN/DAE instead of the best dev epoch; eval named <eval>_final")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trees", type=int, default=5000)
    ap.add_argument("--patience", type=int, default=0, help="xgb early stopping on dev (0 = off)")
    ap.add_argument("--out", type=Path, default=Path("results/repro/saha2019_detail"),
                    help="detail tables; the figure table goes to <out>/../saha2019.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarize", action="store_true", help="only write the split and summary tables")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.out, a.tag)
    a.out.mkdir(parents=True, exist_ok=True)
    fpred = a.out / f"saha2019{a.tag}_preds.csv"
    finfo = a.out / f"saha2019{a.tag}_runs.csv"
    flog = open(a.out / f"saha2019{a.tag}_log.txt", "a")

    def log(*s):
        msg = time.strftime("%H:%M:%S ") + " ".join(map(str, s))
        print(msg, flush=True)
        flog.write(msg + "\n"); flog.flush()

    log("args", vars(a))
    C, y, subj, block, sec = load(a.data)
    log("loaded", C.shape, "trials", len(y), "participants", len(np.unique(subj)))
    tri = np.tril_indices(C.shape[1])
    vec = C[:, tri[0], tri[1]]  # 1891 lower triangle incl. diagonal
    Yph = np.array([PHON[LABELS[k]] for k in y])
    done = set()
    if fpred.exists():
        old = pd.read_csv(fpred)
        done = set(zip(old["eval"], old["split"], old["stage"]))

    def save(rows, info_rows):
        pd.DataFrame(rows).to_csv(fpred, mode="a", header=not fpred.exists(), index=False)
        if info_rows:
            pd.DataFrame(info_rows).to_csv(finfo, mode="a", header=not finfo.exists(), index=False)

    def rows_for(ev, sp, stage, model, target, te, yt, pr):
        return [dict(eval=ev, split=sp, stage=stage, model=model, target=target, trial=int(i), subject=subj[i],
                     block=int(block[i]), y=int(t), pred=int(p)) for i, t, p in zip(te, yt, pr)]

    for ev0 in a.evals:
        ev = ev0 + ("_final" if a.final_epoch else "")
        for sp, tr, dv, te in splits(ev0, subj, block, a.seeds):
            if a.only and sp not in a.only:
                continue
            seed = int(sp[4:]) if ev0 == "A" else (int(sp[5:]) if ev0 == "B" else 1000 + list(np.unique(subj)).index(sp[5:]))
            vs = standardize(vec, tr)
            img = np.zeros((len(y),) + C.shape[1:], np.float32)
            img[:, tri[0], tri[1]] = vs
            img[:, tri[1], tri[0]] = vs
            if "lr" in a.stages and (ev, sp, "lr") not in done:
                rows = []
                t0 = time.time()
                pr, c = lr_baseline(C, y, tr, dv, te)
                rows += rows_for(ev, sp, "lr", "tangent_lr", "token", te, y[te], pr)
                msg = [f"token={np.mean(pr == y[te]):.3f}(C={c})"]
                for j, t in enumerate(TASKS):
                    pr, c = lr_baseline(C, Yph[:, j], tr, dv, te)
                    rows += rows_for(ev, sp, "lr", "tangent_lr", t, te, Yph[te, j], pr)
                    msg.append(f"{t}={np.mean(pr == Yph[te, j]):.3f}")
                save(rows, [])
                log(ev, sp, "lr", " ".join(msg), f"{time.time() - t0:.0f}s")
            if "direct" in a.stages and (ev, sp, "direct") not in done:
                _, preds, info = pipeline(img, vs, y, 11, tr, dv, te, seed, a, log=log)
                rows = []
                for m, pr in preds.items():
                    rows += rows_for(ev, sp, "direct", m, "token", te, y[te], pr)
                save(rows, [dict(eval=ev, split=sp, stage="direct", target="token", **info)])
                log(ev, sp, "direct", {m: round(float(np.mean(p == y[te])), 3) for m, p in preds.items()}, info)
            if "phono" in a.stages and (ev, sp, "phono") not in done:
                # two-phase pipeline; R (best dev epoch) and P2 (last epoch, eval <ev>_final) share the nets
                rows, infos = [], []
                Zs = {"best": [], "last": []}
                evn = {"best": ev, "last": ev + "_final"}
                for j, t in enumerate(TASKS):
                    res = pipeline_dual(img, vs, Yph[:, j], 2, tr, dv, te, seed + 10 * (j + 1), a)
                    for v, (Z, preds, info) in res.items():
                        Zs[v].append(Z)
                        for m, pr in preds.items():
                            rows += rows_for(evn[v], sp, "phono", m, t, te, Yph[te, j], pr)
                        infos.append(dict(eval=evn[v], split=sp, stage="phono", target=t, **info))
                        log(evn[v], sp, "phono", t,
                            {m: round(float(np.mean(p == Yph[te, j])), 3) for m, p in preds.items()})
                for v in ("best", "last"):
                    M = np.stack(Zs[v], 1)  # (n, 6, 128) stacked latents of the six phonological models
                    Ms = standardize(M.reshape(len(y), -1), tr)
                    Z, preds, info = pipeline_dual(Ms.reshape(M.shape), Ms, y, 11, tr, dv, te, seed + 99, a,
                                                   pool=False, variants=(v,))[v]
                    for m, pr in preds.items():
                        rows += rows_for(evn[v], sp, "phono", m, "token_phase2", te, y[te], pr)
                    infos.append(dict(eval=evn[v], split=sp, stage="phono", target="token_phase2", **info))
                    log(evn[v], sp, "phono", "phase2", {m: round(float(np.mean(p == y[te])), 3) for m, p in preds.items()},
                        info)
                save(rows, infos)
    log("done")


if __name__ == "__main__":
    main()
