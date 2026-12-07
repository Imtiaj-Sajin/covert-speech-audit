"""Pooled pretraining and per-participant fine-tuning of the EEGNet decoder (model upgrade, step 1).

For each target participant p:
  1. pretrain on every trial of the other six participants (p is never seen), each participant
     robust-scaled, its bad channels zeroed, and whitened by its own mean covariance (Euclidean
     alignment), with a participant-specific linear input layer (identity at start) before a shared
     EEGNet encoder and object head; early stopping on 10% of these trials;
  2. for each held-out block b of p (leave-one-block-out): scaling, bad channels and alignment are
     fitted on p's training blocks only; a new input layer for p is added and the whole network is
     fine-tuned on p's training blocks, with early stopping on the next training block; the held-out
     block is scored once.
Variants on the same folds: scratch (target participant only), pooled (pretrain on the others, then
fine-tune), and joint (trained from the start on the others plus the target's training blocks, with
early stopping on the target's inner validation block).

    python code/pooled.py derivatives/epochs --window picture --seeds 0 --out results/pooled_picture.csv
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import fractional_matrix_power
from sklearn.metrics import balanced_accuracy_score

import folds
import model as M

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, MAX_EPOCHS, PATIENCE = 64, 150, 20


def prepare(X, fit_mask):
    """Robust scaling, bad channels zeroed, and Euclidean alignment, all fitted on fit_mask trials."""
    prep = folds.FoldPrep().fit(X[fit_mask])
    Xs = np.zeros_like(X, dtype=np.float32)
    Xs[:, prep.good] = prep._scale(X[:, prep.good])
    keep = prep._ptp(Xs[:, prep.good]) <= prep.threshold
    R = Xs[fit_mask & keep].astype(np.float64)
    C = np.mean([x @ x.T / x.shape[1] for x in R], axis=0)
    C += 1e-3 * np.trace(C) / len(C) * np.eye(len(C))
    W = np.real(fractional_matrix_power(C, -0.5))
    return np.einsum("cd,ndt->nct", W, Xs).astype(np.float32), keep


class Pooled(nn.Module):
    def __init__(self, n_subjects, n_channels, n_times, n_classes, dropout=0.25):
        super().__init__()
        self.subject = nn.ModuleList([self._eye(n_channels) for _ in range(n_subjects)])
        self.encoder = M.EEGNetEncoder(n_channels, n_times=n_times, dropout=dropout)
        self.head = nn.Linear(self.encoder.out_dim, n_classes)

    @staticmethod
    def _eye(c):
        lin = nn.Linear(c, c, bias=False)
        nn.init.eye_(lin.weight)
        return lin

    def forward(self, x, s):
        x = torch.stack([self.subject[int(k)](xi.T).T for xi, k in zip(x, s)])
        return self.head(self.encoder(x))


def fit(net, X, y, s, val, seed, lr):
    """Class-balanced minibatches, early stopping on the validation trials (never the test block)."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    Xt, yt, st = (torch.tensor(a) for a in (X, y, s))
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    best, best_state, wait = -1, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(len(tr) // BATCH, 1)):
            loss = F.cross_entropy(net(Xt[b].to(DEV), st[b]), yt[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = score(net, X[va], y[va], s[va])
        if acc > best:
            best, best_state, wait = acc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net


@torch.no_grad()
def predict(net, X, s):
    net.eval()
    out = [net(torch.tensor(X[i:i + 256]).to(DEV), s[i:i + 256]).argmax(1).cpu().numpy()
           for i in range(0, len(X), 256)]
    return np.concatenate(out) if out else np.array([], int)


def score(net, X, y, s):
    return balanced_accuracy_score(y, predict(net, X, s)) if len(y) else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--window", default="picture", choices=["picture", "action", "silent", "overt"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--out", type=Path, default=Path("results/pooled.csv"))
    ap.add_argument("--crop", type=float, nargs=2, help="seconds from window onset, e.g. 0.05 0.75")
    ap.add_argument("--models", nargs="+", default=["pooled", "scratch", "joint"])
    ap.add_argument("--tag", default="", help="suffix for prediction files")
    a = ap.parse_args()
    data = {p.stem: folds.load(p) for p in sorted(a.epochs.glob("sub-*.npz"))}
    W = {k: folds.window(d["X"], d["times"], a.window) for k, d in data.items()}
    if a.crop:
        i0, i1 = (int(round(t * 200)) for t in a.crop)
        W = {k: v[..., i0:i1] for k, v in W.items()}
    Y = {k: d["y"] - d["y"].min() for k, d in data.items()}
    names = list(data)
    rows = []
    targets = [n for n in names if not a.subjects or n[4:] in a.subjects]
    for seed in a.seeds:
        for p in targets:
            others = [n for n in names if n != p]
            Xo, yo, so = [], [], []
            for i, q in enumerate(others):
                Xq, keep = prepare(W[q], np.ones(len(Y[q]), bool))
                Xo.append(Xq[keep]); yo.append(Y[q][keep]); so.append(np.full(keep.sum(), i))
            Xo, yo, so = np.concatenate(Xo), np.concatenate(yo), np.concatenate(so)
            val = np.random.RandomState(seed).rand(len(yo)) < 0.1
            n_ch, n_t = Xo.shape[1], Xo.shape[2]
            pre = None
            if "pooled" in a.models:
                pre = Pooled(len(others) + 1, n_ch, n_t, 6).to(DEV)
                pre = fit(pre, Xo, yo, so, val, seed, lr=1e-3)
            blocks = np.unique(data[p]["block"])
            pred = {k: np.full(len(Y[p]), -1) for k in a.models}
            for j, b in enumerate(blocks):
                test = data[p]["block"] == b
                Xp, keep = prepare(W[p], ~test)
                inner = data[p]["block"] == blocks[(j + 1) % len(blocks)]
                tr = ~test & keep
                sp = np.full(len(Y[p]), len(others))
                for kind in pred:
                    if kind == "joint":  # others (never validated on) plus the target's training blocks
                        net = Pooled(len(others) + 1, n_ch, n_t, 6).to(DEV)
                        Xj = np.concatenate([Xo, Xp[tr]]); yj = np.concatenate([yo, Y[p][tr]])
                        sj = np.concatenate([so, sp[tr]]); vj = np.concatenate([np.zeros(len(yo), bool), inner[tr]])
                        net = fit(net, Xj, yj, sj, vj, seed, lr=1e-3)
                    else:
                        net = copy.deepcopy(pre) if kind == "pooled" else Pooled(len(others) + 1, n_ch, n_t, 6).to(DEV)
                        net = fit(net, Xp[tr], Y[p][tr], sp[tr], inner[tr], seed, lr=3e-4 if kind == "pooled" else 1e-3)
                    te = test & keep
                    pred[kind][te] = predict(net, Xp[te], sp[te])
            for kind, pr in pred.items():
                ok = pr >= 0
                acc = balanced_accuracy_score(Y[p][ok], pr[ok])
                rows.append(dict(participant=p, window=a.window, model=kind + a.tag, seed=seed, balanced_acc=acc))
                np.save(Path("results") / f"pooled_{a.window}_{kind}{a.tag}_{p}_seed{seed}_pred.npy", pr)
                print(f"seed {seed} {p} {a.window} {kind:8s} {100 * acc:.1f}%", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    print((100 * df.groupby("model").balanced_acc.mean()).round(1).to_string())


if __name__ == "__main__":
    main()
