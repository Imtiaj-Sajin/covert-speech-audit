"""Audit runner: P1 / P2 / P3 x {task, rest} for the three deep networks, any dataset.

Input, one npz per participant: X (trials, channels, samples) task window, X_rest (same shape) PRE-CUE window
of the same trials, y, block (session; or recording block when there is one session: report it as
"block-held-out"), sfreq. Same labels, folds, recipe and seeds for task and rest. Recipe and protocols as
forward_k_nieto_dl.py (VC-DATNet repository loop).

    python code/forward_k_audit.py DATA_DIR OUT.csv [seeds, e.g. 0]
"""
import glob
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2] / "external" / "VC-DATNet"
sys.path[:0] = [str(REPO / "benchmark"), str(REPO / "training")]

import braindecode.models as bm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

import common as sw
from bench_vcdatnet_tol import make_datnet

DEV = torch.device("cuda")
SEEDS = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
MODELS = {
    "VC-DATNet": lambda C, T, K, sf: make_datnet(C, T, K),
    "ShallowFBCSPNet": lambda C, T, K, sf: bm.ShallowFBCSPNet(
        n_chans=C, n_outputs=K, n_times=T, sfreq=sf,
        # pre-registered: windows under 200 samples use pool 35 / stride 7 (task and rest alike)
        **({"pool_time_length": 35, "pool_time_stride": 7} if T < 200 else {})),
    "EEGNet": lambda C, T, K, sf: bm.EEGNet(n_chans=C, n_outputs=K, n_times=T, sfreq=sf)}


def fit(model, X, y, tr, te, seed, sfreq):
    """common.run_fold, returning ((best balanced, best plain), (final balanced, final plain))."""
    sw.set_seed(seed)
    net = MODELS[model](X.shape[1], X.shape[2], int(y.max()) + 1, sfreq).to(DEV)
    tl = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr])), batch_size=sw.BATCH,
                    shuffle=True, drop_last=True)
    Xte = torch.from_numpy(X[te]).to(DEV)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=sw.LABEL_SMOOTH)
    opt = torch.optim.AdamW(net.parameters(), lr=sw.LR, weight_decay=sw.WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sw.EPOCHS * max(1, len(tl)))
    best_b = best_p = 0.0
    for _ in range(sw.EPOCHS):
        net.train()
        for xb, yb in tl:
            xm, ya, yb2, lam = sw.mixup(xb.to(DEV), yb.to(DEV), sw.MIXUP_A)
            opt.zero_grad(set_to_none=True)
            logit = net(xm)
            loss = lam * loss_fn(logit, ya) + (1 - lam) * loss_fn(logit, yb2)
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            pred = net(Xte).argmax(1).cpu().numpy()
        bal, plain = balanced_accuracy_score(y[te], pred), float((pred == y[te]).mean())
        best_b, best_p = max(best_b, bal), max(best_p, plain)
    return (best_b, best_p), (bal, plain)


def main(src, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["participant"], r["model"], r["seed"], r["window"]) for r in rows}
    files = sorted(glob.glob(str(Path(src) / "*.npz")))
    assert files, src
    for seed in SEEDS:
        for f in files:
            d = np.load(f)
            name, sf, block = Path(f).stem, float(d["sfreq"]), d["block"]
            y = np.unique(d["y"], return_inverse=True)[1].astype(np.int64)
            assert len(np.unique(block)) >= 2 and d["X"].shape == d["X_rest"].shape, f
            for window, key in (("task", "X"), ("rest", "X_rest")):
                # filtered after cutting, so nothing outside the window can leak in
                X = sw.ztrial(sw.bandpass(d[key].astype(np.float32), 4, 40, sf))
                for model in MODELS:
                    if (name, model, seed, window) in done:
                        continue
                    t = time.time()
                    kf = StratifiedKFold(5, shuffle=True, random_state=seed)
                    mixed = [fit(model, X, y, tr, te, seed, sf) for tr, te in kf.split(X, y)]
                    held = [fit(model, X, y, np.flatnonzero(block != b), np.flatnonzero(block == b), seed, sf)[1]
                            for b in np.unique(block)]
                    for prot, v in (("P1", [m[0] for m in mixed]), ("P2", [m[1] for m in mixed]), ("P3", held)):
                        rows.append(dict(participant=name, model=model, seed=seed, window=window, protocol=prot,
                                         chance=1 / (int(y.max()) + 1),
                                         balanced_acc=float(np.mean([a for a, _ in v])),
                                         plain_acc=float(np.mean([b for _, b in v]))))
                    pd.DataFrame(rows).to_csv(out, index=False)
                    print(name, window, model, seed, [round(100 * r["balanced_acc"], 1) for r in rows[-3:]],
                          f"{time.time() - t:.0f}s", flush=True)
        part = pd.DataFrame(rows).groupby(["window", "model", "protocol", "participant"]).balanced_acc.mean()
        print("SEED_DONE", seed)
        print((100 * part.groupby(["window", "model", "protocol"]).mean()).round(2).to_string(), flush=True)
    print("AUDIT_DONE", src)


if __name__ == "__main__":
    main(*sys.argv[1:3])
