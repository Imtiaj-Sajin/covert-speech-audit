"""Pilot: an aligned looped transformer for single-trial decoding, compared with AlignEEG.

Looped transformer: one transformer encoder layer applied L times with shared weights (input injected
at every loop), on time patches of the Euclidean-aligned signal; mean over patches, linear read-out.
Weight sharing gives depth with few parameters, which may suit 100-300 trials per participant.

Evaluation as AlignEEG: leave-one-block-out; robust scaling and alignment fitted on the training blocks
(pooled.prepare); early stopping on the last training block; the held-out block is scored once.
Window: the first second after onset (the AlignEEG candidates' range).

    python code/looped_transformer.py derivatives/epochs --onset 0 --tag meg_picture --out results/looped_meg_picture.csv
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

import folds
from pooled import prepare

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH, MAX_EPOCHS, PATIENCE = 32, 200, 25


class LoopedTransformer(nn.Module):
    def __init__(self, n_ch, n_cls, patch, d=64, loops=6, heads=4, dropout=0.25):
        super().__init__()
        self.embed = nn.Conv1d(n_ch, d, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 64, d))
        self.block = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                                batch_first=True, norm_first=True)
        self.loops = loops
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_cls)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x0 = self.drop(self.embed(x).transpose(1, 2))          # batch x patches x d
        x0 = x0 + self.pos[:, :x0.shape[1]]
        h = x0
        for _ in range(self.loops):                            # the same layer, applied repeatedly
            h = self.block(h + x0)
        return self.head(self.norm(h.mean(1)))


def train(X, y, tr, va, n_cls, patch, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = LoopedTransformer(X.shape[1], n_cls, patch).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    best, state, wait = -1, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(len(tr) // BATCH, 1)):
            loss = F.cross_entropy(net(Xt[b].to(DEV)), yt[b].to(DEV), label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = balanced_accuracy_score(y[va], predict(net, Xt[va]))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    return net


@torch.no_grad()
def predict(net, X):
    net.eval()
    return np.concatenate([net(X[i:i + 256].to(DEV)).argmax(1).cpu().numpy() for i in range(0, len(X), 256)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onset", type=float, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for p in sorted(a.epochs.glob("sub-*.npz")):
        d = folds.load(p)
        y = d["y"] - d["y"].min()
        rel = d["times"] - a.onset
        sel = (rel >= -1e-9) & (rel < 1.0 - 1e-9)
        X = d["X"][..., sel].astype(np.float32)
        sf = 1.0 / np.median(np.diff(d["times"]))
        patch = max(1, int(round(0.05 * sf)))                 # 50 ms patches
        n_cls = len(np.unique(y))
        pred = np.full(len(y), -1)
        for b in np.unique(d["block"]):
            test = d["block"] == b
            train_blocks = [c for c in np.unique(d["block"]) if c != b]
            Xa, keep = prepare(X, ~test)
            Xa = Xa / (Xa[~test & keep].std() + 1e-8)
            val = (d["block"] == train_blocks[-1]) & keep
            tr = np.flatnonzero(~test & ~val & keep)
            net = train(Xa, y, tr, np.flatnonzero(val), n_cls, patch, a.seed)
            te = np.flatnonzero(test & keep)
            pred[te] = predict(net, torch.tensor(Xa[te], dtype=torch.float32))
        ok = pred >= 0
        rows.append(dict(participant=p.stem, balanced_acc=balanced_accuracy_score(y[ok], pred[ok])))
        print(p.stem, round(100 * rows[-1]["balanced_acc"], 1), flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print("mean", round(100 * pd.DataFrame(rows).balanced_acc.mean(), 1))


if __name__ == "__main__":
    main()
