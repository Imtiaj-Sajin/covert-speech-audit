"""Looped transformer on Chisco with supervised cross-participant pretraining and an LDA ensemble
(amendment of docs/looped_transformer_plan.md, written before any held-out score).

For each held-out recording day:
  1. per participant: robust scaling and Euclidean alignment fitted on the other days (pooled.prepare);
     separately, robust scaling only (folds.FoldPrep) for the shrinkage-LDA baseline;
  2. one looped transformer with a linear input layer per participant (identity at start), trained with
     cross-entropy on the labelled training trials of all five participants (each participant's last
     training day held back for early stopping);
  3. per participant: fine-tuning on that participant's training days (early stopping on its last
     training day);
  4. ensemble: transformer and LDA class probabilities averaged with weight w (0 to 1 in steps of 0.25)
     chosen on the last training day; held-out day scored once.

    python code/chisco_looped_sup.py G:/ci_data/chisco_deriv/chisco --out results/chisco_looped_sup.csv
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
from chisco_looped import Looped, PATCH, T0, T1, augment
from pooled import prepare
from searchlight import length_labels

DEV = "cuda"
BATCH, PRE_MAX, PRE_PATIENCE, FT_MAX, FT_PATIENCE = 128, 30, 5, 60, 8
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


class Multi(nn.Module):
    """Participant-specific channel mixing (identity at start) followed by the shared looped transformer."""

    def __init__(self, n_sub, n_ch, n_patches):
        super().__init__()
        self.inp = nn.ModuleList([nn.Linear(n_ch, n_ch, bias=False) for _ in range(n_sub)])
        for m in self.inp:
            nn.init.eye_(m.weight)
        self.net = Looped(n_ch, n_patches)

    def forward(self, x, s):
        W = torch.stack([m.weight for m in self.inp])[s.to(x.device)]   # batch x ch x ch
        return self.net(torch.einsum("bdc,bct->bdt", W, x))


def batches(idx, rng, size):
    return np.array_split(rng.permutation(idx), max(len(idx) // size, 1))


@torch.no_grad()
def proba(model, X, sid):
    model.eval()
    out = []
    for i in range(0, len(X), 256):
        x = torch.tensor(X[i:i + 256], dtype=torch.float32, device=DEV)
        out.append(F.softmax(model(x, torch.full((len(x),), sid)), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def train(model, data, train_idx, val_idx, max_ep, patience, lr, seed):
    """data: list of (X, y, sid); *_idx: list of (k, trial indices) into data."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    flat = np.array([(k, i) for k, idx in train_idx for i in idx])
    best, state, wait = -1, None, 0
    for _ in range(max_ep):
        model.train()
        for b in batches(np.arange(len(flat)), rng, BATCH):
            ks, ii = flat[b, 0], flat[b, 1]
            x = torch.tensor(np.stack([data[k][0][i] for k, i in zip(ks, ii)]), dtype=torch.float32, device=DEV)
            y = torch.tensor([data[k][1][i] for k, i in zip(ks, ii)], device=DEV)
            sid = torch.tensor([data[k][2] for k in ks])
            loss = F.cross_entropy(model(augment(x), sid), y, label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        accs = [balanced_accuracy_score(data[k][1][idx], proba(model, data[k][0][idx], data[k][2]).argmax(1))
                for k, idx in val_idx if len(idx)]
        acc = float(np.mean(accs))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model


def lda_proba(X, y, tr, others):
    """Time-locked shrinkage LDA (100 ms bins), the paper's baseline; robust scaling fitted on tr."""
    prep = folds.FoldPrep().fit(X[tr])
    A, keep = prep.transform(X)
    feat = folds.bin_time(A, 100.0, 0.1).reshape(len(A), -1)
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(feat[tr & keep], y[tr & keep])
    return [m.predict_proba(feat[o]) for o in others]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    subs = []
    for p in sorted(a.data.glob("sub-*.npz")):
        d = np.load(p)
        sel = (d["times"] >= T0 - 1e-9) & (d["times"] < T1 - 1e-9)
        subs.append(dict(name=p.stem, X=d["X"][..., sel], y=length_labels(d), block=d["block"]))
        print("loaded", p.stem, flush=True)
    n_ch, n_t = subs[0]["X"].shape[1:]
    pred_tf = [np.full(len(s["y"]), -1) for s in subs]
    pred_en = [np.full(len(s["y"]), -1) for s in subs]
    pred_lda = [np.full(len(s["y"]), -1) for s in subs]
    days = sorted(set(np.concatenate([np.unique(s["block"]) for s in subs])))
    for day in days:
        data, tr_idx, va_idx, info = [], [], [], {}
        for k, s in enumerate(subs):
            if day not in s["block"]:
                continue
            train_days = [b for b in np.unique(s["block"]) if b != day]
            Xa, keep = prepare(s["X"].astype(np.float32), s["block"] != day)
            Xa = (Xa / (Xa[(s["block"] != day) & keep].std() + 1e-8)).astype(np.float16)
            val = (s["block"] == train_days[-1]) & keep
            tr = (s["block"] != day) & ~val & keep
            te = (s["block"] == day) & keep
            data.append((Xa, s["y"], k))
            j = len(data) - 1
            tr_idx.append((j, np.flatnonzero(tr)))
            va_idx.append((j, np.flatnonzero(val)))
            info[k] = (j, tr, val, te)
        print(f"day {day}: supervised pretraining on {sum(len(i) for _, i in tr_idx)} trials", flush=True)
        base = train(Multi(len(subs), n_ch, n_t // PATCH).to(DEV), data, tr_idx, va_idx, PRE_MAX, PRE_PATIENCE,
                     5e-4, a.seed)
        for k, (j, tr, val, te) in info.items():
            s = subs[k]
            model = train(copy.deepcopy(base), data, [(j, np.flatnonzero(tr))], [(j, np.flatnonzero(val))],
                          FT_MAX, FT_PATIENCE, 2e-4, a.seed)
            pv, pt = proba(model, data[j][0][val], k), proba(model, data[j][0][te], k)
            lv, lt = lda_proba(s["X"].astype(np.float32), s["y"], tr, [val, te])  # LDA never sees the val day
            yv = s["y"][val]
            w = max(WEIGHTS, key=lambda w: balanced_accuracy_score(yv, (w * pv + (1 - w) * lv).argmax(1)))
            te_i = np.flatnonzero(te)
            pred_tf[k][te_i] = pt.argmax(1)
            pred_en[k][te_i] = (w * pt + (1 - w) * lt).argmax(1)
            pred_lda[k][te_i] = lt.argmax(1)
            yt = s["y"][te]
            print(f"  {s['name']} day {day}: transformer {100 * balanced_accuracy_score(yt, pt.argmax(1)):.1f}  "
                  f"LDA {100 * balanced_accuracy_score(yt, lt.argmax(1)):.1f}  ensemble (w={w}) "
                  f"{100 * balanced_accuracy_score(yt, pred_en[k][te_i]):.1f}", flush=True)
        del data
        torch.cuda.empty_cache()
    rows = []
    Path("results/preds").mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(subs):
        ok = pred_tf[k] >= 0
        row = dict(participant=s["name"])
        for name, pr in (("transformer", pred_tf[k]), ("ensemble", pred_en[k]), ("lda", pred_lda[k])):
            row[name] = balanced_accuracy_score(s["y"][ok], pr[ok])
            np.save(Path("results/preds") / f"chisco_looped_sup_{name}_{s['name']}.npy", pr)
        rows.append(row)
        print(s["name"], {kk: round(100 * v, 1) for kk, v in row.items() if kk != "participant"}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print("mean", (100 * df[["transformer", "ensemble", "lda"]].mean()).round(1).to_dict())


if __name__ == "__main__":
    main()
