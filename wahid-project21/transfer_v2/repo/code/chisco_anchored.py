"""LDA-anchored looped transformer (docs/looped_transformer_plan.md, second amendment).

logits = LDA logits (aligned shrinkage LDA on 100 ms bins over the whole window) + g * transformer logits,
g a learned scalar starting at 0, so the model starts as aligned LDA and learns a correction. The LDA
anchor of a training trial comes from an LDA fitted on the other training days (cross-fitted), so that
the correction is learned against honest anchor errors; validation and held-out trials use the LDA fitted
on all training days of that participant. Training: cross-participant supervised pretraining (participant
input layers) on the training days of all participants of the dataset, then per-participant fine-tuning,
early stopping on the last training day. The held-out block is scored once.

Works for any prepared dataset; Chisco uses --labels length.

    python code/chisco_anchored.py G:/ci_data/chisco_deriv/chisco --onset 0 --full 0,5 --labels length --out results/anchored_chisco.csv
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds
from chisco_looped import Looped, augment
from pooled import prepare

DEV = "cuda"
BATCH, PRE_MAX, PRE_PATIENCE, FT_MAX, FT_PATIENCE = 128, 30, 5, 60, 8


class Anchored(nn.Module):
    def __init__(self, n_sub, n_ch, n_patches, n_cls, patch):
        super().__init__()
        self.inp = nn.Parameter(torch.eye(n_ch).repeat(n_sub, 1, 1))
        self.net = Looped(n_ch, n_patches, n_cls)
        self.patch = patch
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, x, s, anchor):
        x = torch.einsum("bdc,bct->bdt", self.inp[s.to(x.device)], x)
        b, c, t = x.shape
        p = t // self.patch
        tok = x[..., :p * self.patch].reshape(b, c, p, self.patch).permute(0, 2, 1, 3).reshape(b, p, c * self.patch)
        return anchor + self.g * self.net.head(self.net.encode(tok).mean(1))


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def binned(X, sf):
    n = max(1, int(round(0.1 * sf)))
    k = X.shape[-1] // n
    return X[..., :k * n].reshape(*X.shape[:2], k, n).mean(-1).reshape(len(X), -1)


def anchors(F_, y, block, train_days, keep, n_cls):
    """Cross-fitted LDA log-probabilities for training trials; full-training LDA for the rest."""
    A = np.zeros((len(y), n_cls), np.float32)
    for t in train_days:
        fit = np.isin(block, [u for u in train_days if u != t]) & keep
        on = block == t
        A[on] = lda().fit(F_[fit], y[fit]).predict_log_proba(F_[on])
    fit = np.isin(block, train_days) & keep
    rest = ~np.isin(block, train_days)
    A[rest] = lda().fit(F_[fit], y[fit]).predict_log_proba(F_[rest])
    return A


@torch.no_grad()
def predict(model, X, A, sid):
    model.eval()
    out = []
    for i in range(0, len(X), 256):
        x = torch.tensor(X[i:i + 256], dtype=torch.float32, device=DEV)
        a = torch.tensor(A[i:i + 256], device=DEV)
        out.append(model(x, torch.full((len(x),), sid), a).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.array([], int)


def train(model, data, tr_idx, va_idx, max_ep, patience, lr, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    flat = np.array([(k, i) for k, idx in tr_idx for i in idx])
    best, state, wait = -1, None, 0
    for _ in range(max_ep):
        model.train()
        for b in np.array_split(rng.permutation(len(flat)), max(len(flat) // BATCH, 1)):
            ks, ii = flat[b, 0], flat[b, 1]
            x = torch.tensor(np.stack([data[k]["X"][i] for k, i in zip(ks, ii)]), dtype=torch.float32, device=DEV)
            a = torch.tensor(np.stack([data[k]["A"][i] for k, i in zip(ks, ii)]), device=DEV)
            y = torch.tensor([data[k]["y"][i] for k, i in zip(ks, ii)], device=DEV)
            sid = torch.tensor([data[k]["sid"] for k in ks])
            loss = F.cross_entropy(model(augment(x), sid, a), y, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        acc = float(np.mean([balanced_accuracy_score(data[k]["y"][idx], predict(model, data[k]["X"][idx], data[k]["A"][idx],
                                                                                 data[k]["sid"])) for k, idx in va_idx]))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--onset", type=float, required=True)
    ap.add_argument("--full", required=True, help="window start,end in s relative to the onset")
    ap.add_argument("--labels", choices=["length"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    w0, w1 = (float(v) for v in a.full.split(","))
    subs = []
    for p in sorted(a.data.glob("sub-*.npz")):
        d = np.load(p)
        rel = d["times"] - a.onset
        sel = (rel >= w0 - 1e-9) & (rel < w1 - 1e-9)
        if a.labels == "length":
            from searchlight import length_labels
            y = length_labels(d)
        else:
            y = d["y"] - d["y"].min()
        subs.append(dict(name=p.stem, X=d["X"][..., sel], y=y, block=d["block"],
                         sf=1.0 / np.median(np.diff(d["times"]))))
        print("loaded", p.stem, subs[-1]["X"].shape, flush=True)
    n_ch, n_t = subs[0]["X"].shape[1:]
    sf = subs[0]["sf"]
    patch = max(1, int(round(0.05 * sf)))
    n_cls = len(np.unique(np.concatenate([s["y"] for s in subs])))
    preds = {k: np.full(len(s["y"]), -1) for k, s in enumerate(subs)}
    lda_preds = {k: np.full(len(s["y"]), -1) for k, s in enumerate(subs)}
    gains = []
    blocks = sorted(set(np.concatenate([np.unique(s["block"]) for s in subs])))
    for blk in blocks:
        data, tr_idx, va_idx, info = [], [], [], {}
        for k, s in enumerate(subs):
            if blk not in s["block"] or s["X"].shape[1] != n_ch:
                continue
            train_days = [b for b in np.unique(s["block"]) if b != blk]
            Xa, keep = prepare(s["X"].astype(np.float32), s["block"] != blk)
            scale = Xa[(s["block"] != blk) & keep].std() + 1e-8
            A = anchors(binned(Xa, sf), s["y"], s["block"], train_days, keep, n_cls)
            val = (s["block"] == train_days[-1]) & keep
            tr = (s["block"] != blk) & ~val & keep
            te = (s["block"] == blk) & keep
            data.append(dict(X=(Xa / scale).astype(np.float16), A=A, y=s["y"], sid=k))
            j = len(data) - 1
            tr_idx.append((j, np.flatnonzero(tr)))
            va_idx.append((j, np.flatnonzero(val)))
            info[k] = (j, tr, val, te)
        print(f"block {blk}: pretraining on {sum(len(i) for _, i in tr_idx)} trials", flush=True)
        base = train(Anchored(len(subs), n_ch, n_t // patch, n_cls, patch).to(DEV), data, tr_idx, va_idx,
                     PRE_MAX, PRE_PATIENCE, 5e-4, a.seed)
        for k, (j, tr, val, te) in info.items():
            model = train(copy.deepcopy(base), data, [(j, np.flatnonzero(tr))], [(j, np.flatnonzero(val))],
                          FT_MAX, FT_PATIENCE, 2e-4, a.seed)
            te_i = np.flatnonzero(te)
            preds[k][te_i] = predict(model, data[j]["X"][te_i], data[j]["A"][te_i], k)
            lda_preds[k][te_i] = data[j]["A"][te_i].argmax(1)
            yt = subs[k]["y"][te_i]
            gains.append(float(model.g.item()))
            print(f"  {subs[k]['name']} block {blk}: anchored {100 * balanced_accuracy_score(yt, preds[k][te_i]):.1f}  "
                  f"aligned LDA {100 * balanced_accuracy_score(yt, lda_preds[k][te_i]):.1f}  g={gains[-1]:.2f}", flush=True)
        del data
        torch.cuda.empty_cache()
    rows = []
    Path("results/preds").mkdir(parents=True, exist_ok=True)
    tag = a.out.stem
    for k, s in enumerate(subs):
        ok = preds[k] >= 0
        np.save(Path("results/preds") / f"{tag}_{s['name']}.npy", preds[k])
        rows.append(dict(participant=s["name"], anchored=balanced_accuracy_score(s["y"][ok], preds[k][ok]),
                         aligned_lda=balanced_accuracy_score(s["y"][ok], lda_preds[k][ok])))
        print(s["name"], round(100 * rows[-1]["anchored"], 1), round(100 * rows[-1]["aligned_lda"], 1), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print("mean", (100 * df[["anchored", "aligned_lda"]].mean()).round(1).to_dict())


if __name__ == "__main__":
    main()
