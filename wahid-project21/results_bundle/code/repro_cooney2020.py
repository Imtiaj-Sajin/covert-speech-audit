"""Claim 3: Cooney, Folli & Coyle 2020 (Sensors 20:4629), EEGNet on Coretto imagined vowels, 30.25 +/- 2.73 % ("inter").

Our re-implementation (the paper names braindecode but no code of its own). From the paper (Sec. 2.2-2.4):
  data    imagined vowels, every trial (no trial rejection described); 2-40 Hz FIR, 128 Hz, ICA blink removal
          (arrays from code/repro_coretto_prep.py, cooney1_SNN.npz)
  model   braindecode EEGNet (pinned 1.8.1; F1 8, D 2, kernel 64, mean pooling), dropout 0.5, log-softmax output as in
          the 2020 braindecode models, Adam, batch 64
  nCV     per participant, 4 outer folds (75/25) x 4 inner folds (75/25); HP grid activation {ELU, square, ReLU, leaky
          ReLU} x lr {1e-3, 1e-2, 1e-1, 1} x epochs {20, 40, 60, 80} x loss {NLL, CE}; "inter": one HP set, the best
          mean inner validation accuracy over all participants; the final model (selected HPs) is trained on the outer
          training folds and tested on the outer test fold; accuracy = mean over the 4 outer folds
  Equalities used: epochs 20/40/60/80 are read from one 80-epoch run (constant lr, no schedule in the paper);
  NLL on log-softmax output equals CE, so the loss HP is a tie (reported as NLL).
  Folds: StratifiedKFold(shuffle, seed 0) (the paper states neither stratification nor seed).
Protocols:  R  selected HPs incl. selected epoch count, final model on the outer folds (the authors' rule)
            P1 best test epoch (1..80) of that final model;  P2 same folds, epoch 80 (end of the grid)
            P3 4-fold GroupKFold over vowel blocks, selected activation and lr, selected epoch count, final epoch

    python repro_cooney2020.py --data DIR --stage grid --out grid.csv     (inner-fold grid, all participants)
    python repro_cooney2020.py --data DIR --stage final --grid grid.csv --out final.csv
"""
import argparse
import glob
import itertools
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from braindecode.models import EEGNet
from sklearn.model_selection import GroupKFold, StratifiedKFold

ACTS = ["elu", "square", "relu", "leaky_relu"]
LRS = [1e-3, 1e-2, 1e-1, 1.0]
EPOCH_GRID = [20, 40, 60, 80]
BS = 64
DEV = "cuda"


class Square(nn.Module):
    def forward(self, x):
        return x * x


ACT = {"elu": nn.ELU, "square": Square, "relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}


def load(data, s):
    hit = glob.glob(os.path.join(data, "**", f"cooney1_S{s:02d}.npz"), recursive=True)[0]
    d = np.load(hit)
    return d["X"].astype(np.float32), d["y"].astype(int), d["block"]


def run(X, y, tr, te, act, lr, seed, epochs=80):
    """Train on tr for `epochs`; return test accuracy after every epoch."""
    torch.manual_seed(seed)
    model = EEGNet(n_chans=6, n_outputs=5, n_times=X.shape[-1], activation=ACT[act], drop_prob=0.5).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr = torch.tensor(X[tr], device=DEV), torch.tensor(y[tr], device=DEV)
    Xte, yte = torch.tensor(X[te], device=DEV), torch.tensor(y[te], device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    accs = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g).to(DEV)
        for i in range(0, len(tr), BS):
            idx = perm[i:i + BS]
            if len(idx) < 2:
                continue
            loss = F.nll_loss(F.log_softmax(model(Xtr[idx]), 1), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xte)
            accs.append(np.nan if not torch.isfinite(out).all() else (out.argmax(1) == yte).float().mean().item())
    return accs


def outer_folds(y):
    return list(StratifiedKFold(4, shuffle=True, random_state=0).split(np.zeros(len(y)), y))


def stage_grid(a):
    rows, done = [], set()
    if os.path.exists(a.out):
        rows = pd.read_csv(a.out).to_dict("records")
        done = {(r["participant"], r["outer"], r["inner"], r["act"], r["lr"]) for r in rows}
    for s in a.subjects:
        X, y, _ = load(a.data, s)
        for o, (otr, _) in enumerate(outer_folds(y)):
            inner = StratifiedKFold(4, shuffle=True, random_state=0).split(np.zeros(len(otr)), y[otr])
            for i, (itr, iva) in enumerate(inner):
                t0 = time.time()
                for act, lr in itertools.product(ACTS, LRS):
                    if (s, o, i, act, lr) in done:
                        continue
                    acc = run(X, y, otr[itr], otr[iva], act, lr, seed=100 * o + i)
                    rows.append(dict(participant=s, outer=o, inner=i, act=act, lr=lr,
                                     **{f"val_ep{e}": acc[e - 1] for e in EPOCH_GRID}))
                pd.DataFrame(rows).to_csv(a.out, index=False)
                print(f"S{s:02d} outer{o} inner{i} {time.time() - t0:.0f}s", flush=True)


def select(grid):
    g = grid.melt(id_vars=["participant", "outer", "inner", "act", "lr"], var_name="ep", value_name="acc")
    g["ep"] = g.ep.str.replace("val_ep", "").astype(int)
    g["acc"] = g.acc.fillna(0.0)
    inter = g.groupby(["act", "lr", "ep"]).acc.mean()
    intra = g.groupby(["participant", "act", "lr", "ep"]).acc.mean()
    return inter.idxmax(), inter, intra


def stage_final(a):
    grid = pd.read_csv(a.grid)
    (act, lr, ep), inter, _ = select(grid)
    print(f"inter selection: act={act} lr={lr} epochs={ep} (mean inner val acc {inter.max():.4f}); "
          f"top 5:\n{inter.sort_values(ascending=False).head()}", flush=True)
    rows = []
    for s in a.subjects:
        X, y, blk = load(a.data, s)
        for o, (tr, te) in enumerate(outer_folds(y)):
            acc = run(X, y, tr, te, act, lr, seed=1000 + o)
            rows.append(dict(participant=s, scheme="nested", fold=o, act=act, lr=lr, sel_ep=ep, R=acc[ep - 1],
                             P1=np.nanmax(acc), P2=acc[-1], epoch_acc=" ".join(f"{x:.4f}" for x in acc)))
        for o, (tr, te) in enumerate(GroupKFold(4).split(X, y, blk)):
            acc = run(X, y, tr, te, act, lr, seed=2000 + o, epochs=ep)
            rows.append(dict(participant=s, scheme="block", fold=o, act=act, lr=lr, sel_ep=ep, P3=acc[-1],
                             epoch_acc=" ".join(f"{x:.4f}" for x in acc)))
        r = pd.DataFrame(rows)
        r = r[r.participant == s]
        print(f"S{s:02d} R={r.R.mean():.3f} P1={r.P1.mean():.3f} P2={r.P2.mean():.3f} P3={r.P3.mean():.3f}",
              flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stage", choices=["grid", "final"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid")
    ap.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 16)))
    a = ap.parse_args()
    (stage_grid if a.stage == "grid" else stage_final)(a)
