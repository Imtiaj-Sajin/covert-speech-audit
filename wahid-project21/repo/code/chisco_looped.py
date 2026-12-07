"""Pretrained, aligned looped transformer on Chisco sentence length (design: docs/looped_transformer_plan.md).

For each held-out recording day: (1) per participant, robust scaling and Euclidean alignment fitted on
the other days; (2) self-supervised masked-patch pretraining of one looped transformer on the other days
of all five participants; (3) per participant, fine-tuning on the training days (early stopping on the
last training day) and one score on the held-out day. Labels: sentence length in tertiles.

    python code/chisco_looped.py G:/ci_data/chisco_deriv/chisco --out results/chisco_looped.csv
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

from pooled import prepare
from searchlight import length_labels

DEV = "cuda"
PATCH, D, LOOPS, HEADS = 5, 128, 8, 4          # 50 ms patches at 100 Hz
T0, T1 = 0.0, 5.0                              # reading window
MASK, PRE_EPOCHS = 0.4, 15
FT_MAX, FT_PATIENCE, BATCH = 60, 8, 64


class Looped(nn.Module):
    def __init__(self, n_ch, n_patches, n_cls=3):
        super().__init__()
        self.embed = nn.Linear(n_ch * PATCH, D)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, D))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, D))
        self.block = nn.TransformerEncoderLayer(D, HEADS, dim_feedforward=2 * D, dropout=0.1,
                                                batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(D)
        self.recon = nn.Linear(D, n_ch * PATCH)
        self.head = nn.Linear(D, n_cls)

    @staticmethod
    def patches(x):                                   # batch x ch x time -> batch x patches x (ch*PATCH)
        b, c, t = x.shape
        p = t // PATCH
        return x[..., :p * PATCH].reshape(b, c, p, PATCH).permute(0, 2, 1, 3).reshape(b, p, c * PATCH)

    def encode(self, tokens, mask=None):
        x0 = self.embed(tokens)
        if mask is not None:
            x0 = torch.where(mask[..., None], self.mask_token.expand_as(x0), x0)
        x0 = x0 + self.pos
        h = x0
        for _ in range(LOOPS):                        # one layer, applied repeatedly, input injected
            h = self.block(h + x0)
        return self.norm(h)

    def forward(self, x):
        return self.head(self.encode(self.patches(x)).mean(1))


def augment(x):
    shift = int(np.random.randint(-PATCH, PATCH + 1))
    x = torch.roll(x, shift, dims=-1)
    x = x * (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > 0.1)
    return x + 0.1 * torch.randn_like(x)


def pretrain(net, X, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
    for ep in range(PRE_EPOCHS):
        net.train()
        tot = 0
        for b in np.array_split(rng.permutation(len(X)), max(len(X) // 128, 1)):
            x = torch.tensor(X[b], dtype=torch.float32, device=DEV)
            tok = Looped.patches(x)
            mask = torch.rand(tok.shape[:2], device=DEV) < MASK
            rec = net.recon(net.encode(tok, mask))
            loss = F.mse_loss(rec[mask], tok[mask])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"  pretrain epoch {ep + 1}: {tot:.1f}", flush=True)
    return net


@torch.no_grad()
def predict(net, X):
    net.eval()
    return np.concatenate([net(torch.tensor(X[i:i + 256], dtype=torch.float32, device=DEV)).argmax(1).cpu().numpy()
                           for i in range(0, len(X), 256)])


def finetune(base, X, y, tr, va, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    net = copy.deepcopy(base)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-2)
    best, state, wait = -1, None, 0
    for _ in range(FT_MAX):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(len(tr) // BATCH, 1)):
            x = augment(torch.tensor(X[b], dtype=torch.float32, device=DEV))
            loss = F.cross_entropy(net(x), torch.tensor(y[b], device=DEV), label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = balanced_accuracy_score(y[va], predict(net, X[va]))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= FT_PATIENCE:
                break
    net.load_state_dict(state)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    subs = {}
    for p in sorted(a.data.glob("sub-*.npz")):
        d = np.load(p)
        sel = (d["times"] >= T0 - 1e-9) & (d["times"] < T1 - 1e-9)
        subs[p.stem] = dict(X=d["X"][..., sel], y=length_labels(d), block=d["block"])
        print("loaded", p.stem, subs[p.stem]["X"].shape, flush=True)
    n_ch, n_t = next(iter(subs.values()))["X"].shape[1:]
    preds = {s: np.full(len(v["y"]), -1) for s, v in subs.items()}
    days = sorted(set(np.concatenate([np.unique(v["block"]) for v in subs.values()])))
    for day in days:
        aligned = {}
        for s, v in subs.items():
            if day not in v["block"]:
                continue
            Xa, keep = prepare(v["X"].astype(np.float32), v["block"] != day)
            Xa = (Xa / (Xa[(v["block"] != day) & keep].std() + 1e-8)).astype(np.float16)
            aligned[s] = (Xa, keep)
        pool = np.concatenate([Xa[(subs[s]["block"] != day) & keep] for s, (Xa, keep) in aligned.items()])
        print(f"day {day}: pretraining on {len(pool)} trials", flush=True)
        base = pretrain(Looped(n_ch, n_t // PATCH).to(DEV), pool, a.seed)
        del pool
        for s, (Xa, keep) in aligned.items():
            v = subs[s]
            train_days = [b for b in np.unique(v["block"]) if b != day]
            val = (v["block"] == train_days[-1]) & keep
            tr = np.flatnonzero((v["block"] != day) & ~val & keep)
            net = finetune(base, Xa, v["y"], tr, np.flatnonzero(val), a.seed)
            te = np.flatnonzero((v["block"] == day) & keep)
            preds[s][te] = predict(net, Xa[te])
            print(f"  {s} day {day}: {100 * balanced_accuracy_score(v['y'][te], preds[s][te]):.1f}", flush=True)
        del aligned
        torch.cuda.empty_cache()
    rows = []
    Path("results/preds").mkdir(parents=True, exist_ok=True)
    for s, v in subs.items():
        ok = preds[s] >= 0
        np.save(Path("results/preds") / f"chisco_looped_{s}.npy", preds[s])
        rows.append(dict(participant=s, balanced_acc=balanced_accuracy_score(v["y"][ok], preds[s][ok])))
        print(s, round(100 * rows[-1]["balanced_acc"], 1), flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("mean", round(100 * pd.DataFrame(rows).balanced_acc.mean(), 1))


if __name__ == "__main__":
    main()
