"""Train the brainmagick model (Defossez et al., 2023) pooled across all participants.

Fold k holds out block k of every participant; one model with a subject layer is trained on the
remaining blocks of all participants (early stopping on block k+1), and tested on block k.
Preprocessing (folds.FoldPrep) is fitted per participant on its training blocks only.

Usage:
    python code/train_brainmagick.py derivatives/epochs data/zenodo_15789569/raw \
        --window silent --seeds 0 --out results/bm_silent.csv
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

import brainmagick_port as bmp
import folds

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_EPOCHS, PATIENCE, BATCH, LR = 80, 10, 64, 3e-4
mne.set_log_level("ERROR")


def sensor_positions(raw_dir):
    """2D sensor layout in [0, 1] (azimuthal projection of the 3D sensor locations)."""
    raw = mne.io.read_raw_fif(sorted(Path(raw_dir).glob("*.fif"))[0]).pick("meg")
    xyz = np.array([c["loc"][:3] for c in raw.info["chs"]])
    xyz = xyz - xyz.mean(0)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    theta = np.arccos(np.clip(xyz[:, 2], -1, 1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    xy = np.c_[theta * np.cos(phi), theta * np.sin(phi)]
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    return xy.astype(np.float32)


def fold_data(d, name, test_block, val_block):
    """Scaled window data with all 64 channel slots (bad channels zeroed, positions invalid)."""
    Xw = folds.window(d["X"], d["times"], name)
    tr = (d["block"] != test_block) & (d["block"] != val_block)
    prep = folds.FoldPrep().fit(Xw[tr])
    Xs, keep = prep.transform(Xw)
    full = np.zeros((len(Xw), Xw.shape[1], Xw.shape[2]), np.float32)
    full[:, prep.good] = Xs
    return full, keep, prep.good


def run(args, seed):
    data = [folds.load(p) for p in sorted(args.epochs.glob("sub-*.npz"))]
    names = [p.stem for p in sorted(args.epochs.glob("sub-*.npz"))]
    pos = [sensor_positions(args.raw / n.replace("sub-", "")) for n in names]
    preds = [np.full(len(d["y"]), -1) for d in data]
    n_blocks = max(len(np.unique(d["block"])) for d in data)

    for k in range(1, n_blocks + 1):
        Xtr, ytr, str_, ptr, Xva, yva, sva, pva, test = [], [], [], [], [], [], [], [], []
        P_by_s = {}
        for s, d in enumerate(data):
            blocks = np.unique(d["block"])
            if k not in blocks:
                continue
            val_block = blocks[(np.searchsorted(blocks, k) + 1) % len(blocks)]
            X, keep, good = fold_data(d, args.window, k, val_block)
            P = pos[s].copy()
            P[~good] = bmp.INVALID
            P_by_s[s] = P
            y = d["y"] - d["y"].min()
            for mask, Xs, ys, ss, ps in ((d["block"] != k) & (d["block"] != val_block),
                                          Xtr, ytr, str_, ptr), \
                                         ((d["block"] == val_block), Xva, yva, sva, pva):
                m = mask & keep
                Xs.append(X[m]); ys.append(y[m]); ss.append(np.full(m.sum(), s)); ps.append(P)
            te = (d["block"] == k) & keep
            test.append((s, np.flatnonzero(te), X[te], P))
        cat = lambda L: torch.tensor(np.concatenate(L))
        Xtr_t, ytr_t, str_t = cat(Xtr), cat(ytr).long(), cat(str_).long()
        # positions per subject index (bad channels of this fold marked invalid)
        pos_tr = torch.stack([torch.tensor(P_by_s.get(i, pos[i])) for i in range(len(data))])

        torch.manual_seed(seed)
        net = bmp.SimpleConvEncoder(len(data), 6).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
        Xva_t, yva_t, sva_t = cat(Xva).to(DEV), cat(yva), cat(sva).long().to(DEV)
        best, best_state, wait = -1, None, 0
        for epoch in range(MAX_EPOCHS):
            net.train()
            order = torch.randperm(len(ytr_t))
            for i in range(0, len(order), BATCH):
                b = order[i:i + BATCH]
                xb = Xtr_t[b].to(DEV)
                sb = str_t[b].to(DEV)
                logit = net(xb, pos_tr.to(DEV)[sb], sb)
                loss = F.cross_entropy(logit, ytr_t[b].to(DEV))
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pv = torch.cat([net(Xva_t[i:i + 256], pos_tr.to(DEV)[sva_t[i:i + 256]],
                                    sva_t[i:i + 256]).argmax(1).cpu()
                                for i in range(0, len(yva_t), 256)])
            acc = balanced_accuracy_score(yva_t, pv)
            if acc > best:
                best, wait = acc, 0
                best_state = {n: v.detach().clone() for n, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            for s, idx, X, P in test:
                if len(idx):
                    xt = torch.tensor(X).to(DEV)
                    st = torch.full((len(idx),), s, dtype=torch.long, device=DEV)
                    preds[s][idx] = net(xt, pos_tr.to(DEV)[st], st).argmax(1).cpu().numpy()
        print(f"fold {k}: val={best:.3f} epochs={epoch + 1}", flush=True)

    pdir = Path("results/preds")
    pdir.mkdir(parents=True, exist_ok=True)
    for name, p in zip(names, preds):
        np.save(pdir / f"bm_{args.window}_{name}_seed{seed}.npy", p)
    rows = []
    for name, d, p in zip(names, data, preds):
        ok = p >= 0
        y = d["y"] - d["y"].min()
        rows.append(dict(participant=name, window=args.window, seed=seed,
                         balanced_acc=balanced_accuracy_score(y[ok], p[ok]), n_kept=int(ok.sum())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--window", default="silent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, default=Path("results/bm.csv"))
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        rows += run(args, seed)
        df = pd.DataFrame(rows)
        df.to_csv(args.out, index=False)
        print(df[df.seed == seed][["participant", "balanced_acc"]].round(3).to_string(index=False))
        print(f"{args.window} seed={seed} mean={df[df.seed == seed].balanced_acc.mean():.3f}",
              flush=True)


if __name__ == "__main__":
    main()
