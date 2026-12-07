"""Nieto deep networks under three protocols, with the training loop of the VC-DATNet repository.

  P1  StratifiedKFold(5) over all trials (sessions mixed); BEST test score over epochs per fold (as the
      repository's harness; optimistically biased: test data choose the epoch)
  P2  same folds, final epoch
  P3  leave-one-session-out, final epoch
Models: VC-DATNet (external/VC-DATNet, DATNET_KWARGS), braindecode ShallowFBCSPNet and EEGNet. All three use
the repository's benchmark/common.py recipe: bandpass 4-40 Hz then per-trial z-score, 120 epochs, batch 32
(drop last), AdamW lr 5e-4 wd 5e-4, per-step cosine, label smoothing 0.1, mixup 0.3, seeds 0,1,2 (the seed
also seeds the folds). Window 1.5-3.5 s at 200 Hz (the repository used 1.0-3.5 s).
balanced_acc is the mean over folds; plain_acc is the repository's own metric.

    python code/forward_k_nieto_dl.py DATA/inner results/forward/k_nieto_dl_inner.csv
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
MODELS = {"VC-DATNet": make_datnet,
          "ShallowFBCSPNet": lambda C, T, K: bm.ShallowFBCSPNet(n_chans=C, n_outputs=K, n_times=T, sfreq=200.0),
          "EEGNet": lambda C, T, K: bm.EEGNet(n_chans=C, n_outputs=K, n_times=T, sfreq=200.0)}


def fit(model, X, y, tr, te, seed):
    """common.run_fold, returning ((best balanced, best plain), (final balanced, final plain))."""
    sw.set_seed(seed)
    net = MODELS[model](X.shape[1], X.shape[2], 4).to(DEV)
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
    done = {(r["participant"], r["model"], r["seed"]) for r in rows}
    data = {}
    for f in sorted(glob.glob(str(Path(src) / "sub-*.npz"))):
        d = np.load(f)
        data[Path(f).stem] = (sw.ztrial(sw.bandpass(d["X"].astype(np.float32), 4, 40, 200.0)),
                              d["y"].astype(np.int64), d["block"])
    assert data, src
    # seed outermost: every participant and model is complete for seed 0 before seed 1 starts
    for seed in SEEDS:
        for name, (X, y, block) in data.items():
            for model in MODELS:
                if (name, model, seed) in done:
                    continue
                t = time.time()
                kf = StratifiedKFold(5, shuffle=True, random_state=seed)
                mixed = [fit(model, X, y, tr, te, seed) for tr, te in kf.split(X, y)]
                loso = [fit(model, X, y, np.flatnonzero(block != b), np.flatnonzero(block == b), seed)[1]
                        for b in np.unique(block)]
                for prot, v in (("P1", [m[0] for m in mixed]), ("P2", [m[1] for m in mixed]), ("P3", loso)):
                    rows.append(dict(participant=name, model=model, seed=seed, protocol=prot,
                                     balanced_acc=float(np.mean([a for a, _ in v])),
                                     plain_acc=float(np.mean([b for _, b in v]))))
                pd.DataFrame(rows).to_csv(out, index=False)
                print(name, model, seed, [round(100 * r["balanced_acc"], 1) for r in rows[-3:]],
                      f"{time.time() - t:.0f}s", flush=True)
        print("SEED_DONE", seed, flush=True)
        part = pd.DataFrame(rows).groupby(["model", "protocol", "participant"]).balanced_acc.mean()
        print((100 * part.groupby(["model", "protocol"]).mean()).round(2).to_string(), flush=True)
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    per = df.groupby(["model", "protocol", "participant"]).balanced_acc.mean()
    print((100 * per.groupby(["model", "protocol"]).mean()).round(2).to_string())
    for model in MODELS:
        a, b = per[model]["P1"], per[model]["P3"]
        print(model, f"P1>P3 in {(a > b).sum()}/{len(a)}, one-sided Wilcoxon p = "
              f"{wilcoxon(a, b, alternative='greater').pvalue:.3g}")
    print("NIETO_DL_DONE", src)


if __name__ == "__main__":
    main(*sys.argv[1:3])
