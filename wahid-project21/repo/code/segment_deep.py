"""Random segment splits with a deep decoder (audit): EEGNet on 1 s segments of the imagined window.

The common deep-learning pipeline for imagined-speech EEG: cut each imagined window into short
segments and split the segments at random into training, validation and test sets. Here the same
EEGNet is trained on the same segments with two splits:
  random   segments shuffled at random (80/20, ten repetitions); segments of one trial on both sides
  block    leave-one-block-out; no segment of a test trial in training
Robust scaling and bad channels are fitted on the training segments (folds.FoldPrep); early stopping
on 10% of the training segments (random) or on the next block (block). Predictions are saved per
segment for the permutation tests of code/audit.py.

    python code/segment_deep.py derivatives/feis --name feis --win 0 5 --seeds 0 1 2
"""
import argparse
import copy
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

import folds
import model as M
from audit import crop, segments

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, MAX_EPOCHS, PATIENCE = 64, 120, 15


class Net(nn.Module):
    def __init__(self, n_ch, n_t, n_cls):
        super().__init__()
        self.enc = M.EEGNetEncoder(n_ch, n_times=n_t)
        self.head = nn.Linear(self.enc.out_dim, n_cls)

    def forward(self, x):
        return self.head(self.enc(x))


@torch.no_grad()
def predict(net, X):
    net.eval()
    return np.concatenate([net(torch.tensor(X[i:i + 512]).to(DEV)).argmax(1).cpu().numpy()
                           for i in range(0, len(X), 512)]) if len(X) else np.array([], int)


def train(X, y, val, n_cls, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = Net(X.shape[1], X.shape[2], n_cls).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    best, state, wait = -1, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(len(tr) // BATCH, 1)):
            loss = F.cross_entropy(net(Xt[b].to(DEV)), yt[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = balanced_accuracy_score(y[va], predict(net, X[va]))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    return net


def scaled(S, fit):
    prep = folds.FoldPrep().fit(S[fit])
    Z = np.zeros_like(S, dtype=np.float32)
    Z[:, prep.good] = prep._scale(S[:, prep.good])
    return Z


def run(path, win, seed, out_dir, name):
    d = folds.load(path)
    y, block, times = d["y"] - d["y"].min(), d["block"], d["times"]
    sf = 1.0 / np.median(np.diff(times))
    S = segments(d["X"], times, win, sf)
    n_tr, n_seg = S.shape[:2]
    S = S.reshape(n_tr * n_seg, *S.shape[2:])
    ys, bs = np.repeat(y, n_seg), np.repeat(block, n_seg)
    n_cls = len(np.unique(y))
    rows = []
    rng = np.random.RandomState(seed)
    test = rng.rand(len(ys)) < 0.2
    Z = scaled(S, ~test)
    val = (rng.rand(len(ys)) < 0.1) & ~test
    net = train(Z[~test], ys[~test], val[~test], n_cls, seed)
    pred = np.full(len(ys), -1)
    pred[test] = predict(net, Z[test])
    np.save(out_dir / f"segdeep_{name}_random_{path.stem}_seed{seed}.npy", pred)
    rows.append(dict(participant=path.stem, split="random", seed=seed,
                     acc=balanced_accuracy_score(ys[test], pred[test])))
    pred = np.full(len(ys), -1)
    blocks = np.unique(bs)
    for j, b in enumerate(blocks):
        te = bs == b
        Z = scaled(S, ~te)
        inner = bs == blocks[(j + 1) % len(blocks)]
        net = train(Z[~te], ys[~te], inner[~te], n_cls, seed)
        pred[te] = predict(net, Z[te])
    np.save(out_dir / f"segdeep_{name}_block_{path.stem}_seed{seed}.npy", pred)
    rows.append(dict(participant=path.stem, split="block", seed=seed, acc=balanced_accuracy_score(ys, pred)))
    print(path.stem, seed, {r["split"]: round(100 * r["acc"], 1) for r in rows}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--win", type=float, nargs=2, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    out_dir = Path("results/preds")
    rows = []
    for seed in a.seeds:
        for p in sorted(a.data.glob("sub-*.npz")):
            rows += run(p, tuple(a.win), seed, out_dir, a.name)
            pd.DataFrame(rows).to_csv(f"results/segdeep_{a.name}.csv", index=False)
    df = pd.DataFrame(rows)
    print((100 * df.groupby("split").acc.mean()).round(1).to_string())


if __name__ == "__main__":
    main()
