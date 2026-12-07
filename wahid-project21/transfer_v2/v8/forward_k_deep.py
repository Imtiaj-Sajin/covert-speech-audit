"""Deep expert for v9, DEVELOPMENT data only: ShallowFBCSPNet log-probabilities on v8's exact folds.

Folds, trials and preprocessing as v8.run (FoldPrep on the outer training blocks; grouped inner folds).
Fixed recipe, chosen before any result: 120 epochs, batch 32, AdamW lr 5e-4 wd 5e-4, cosine, label
smoothing 0.1, final epoch (nothing selected on held-out trials); probabilities averaged over seeds 0,1,2.
Output per participant (v8 npz layout, expert name "deep"): y, block, scored, test_deep, tr_<b>, te_<b>,
inner_deep_<b> (rows of tr_<b>).

    python forward_k_deep.py karaone ../../data/karaone ../out_deep
    python forward_k_deep.py meg ../../data/meg_epochs ../out_deep
"""
import glob
import sys
import time
from pathlib import Path

import braindecode.models as bm
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

import folds
import forward_v6 as v6

TASKS = {  # tag, window, rest, maxblock, participants (development only)
    "karaone": ("karaone_overt", 5.05, 7.05, "-7:-2", 10**9,
                ["sub-MM05", "sub-MM08", "sub-MM09", "sub-MM10", "sub-MM11", "sub-MM12"]),
    "meg": ("meg_overt", 6.0, 8.0, "separate", 8, None)}
DEV, EPOCHS, BATCH, SEEDS, FLOOR = "cuda", 120, 32, (0, 1, 2), np.log(1e-12)


def deep_logp(Xs, yi, tr, te, C, sf):
    prob = 0
    have = np.unique(yi[tr])
    x = torch.from_numpy(Xs).to(DEV)
    yt = torch.from_numpy(np.searchsorted(have, yi).clip(0, len(have) - 1)).to(DEV)
    idx = np.flatnonzero(tr)
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        net = bm.ShallowFBCSPNet(n_chans=Xs.shape[1], n_outputs=len(have), n_times=Xs.shape[2], sfreq=sf).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=5e-4)
        n_batch = max(1, int(np.ceil(len(idx) / BATCH)))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * n_batch)
        for _ in range(EPOCHS):
            net.train()
            for b in np.array_split(rng.permutation(idx), n_batch):
                b = torch.from_numpy(b).to(DEV)
                opt.zero_grad()
                F.cross_entropy(net(x[b]), yt[b], label_smoothing=0.1).backward()
                opt.step()
                sch.step()
        net.eval()
        with torch.no_grad():
            prob = prob + F.softmax(net(x[torch.from_numpy(np.flatnonzero(te)).to(DEV)]), 1).cpu().numpy()
    out = np.full((te.sum(), C), FLOOR)
    out[:, have] = np.log(prob / len(SEEDS) + 1e-12)
    return out


def run(path, t0, t1, rest, maxblock, out):
    start = time.time()
    X, y, block, times, _ = v6.load(path, t0, t1, rest)
    sf = float(1.0 / np.median(np.diff(times)))
    rel = times - t0
    Xw = X[..., (rel >= -1e-9) & (rel < t1 - t0 - 1e-9)].astype(np.float32)
    classes, yi = np.unique(y, return_inverse=True)
    n, C = len(y), len(classes)
    use = block <= maxblock
    test, scored, save = np.zeros((n, C)), np.zeros(n, bool), {}
    for b in np.unique(block[use]):
        tr0 = use & (block != b)
        prep = folds.FoldPrep().fit(Xw[tr0])
        Xs, keep = prep.transform(Xw)
        tr, te = tr0 & keep, (block == b) & keep
        if te.sum() == 0:
            continue
        inner = np.zeros((n, C))
        ub = np.unique(block[tr])
        for grp in np.array_split(ub, min(4, len(ub))):
            ite = tr & np.isin(block, grp)
            itr = tr & ~np.isin(block, grp)
            inner[ite] = deep_logp(Xs, yi, itr, ite, C, sf)
        test[te] = deep_logp(Xs, yi, tr, te, C, sf)
        scored |= te
        save[f"inner_deep_{b}"] = inner[tr].astype(np.float32)
        save[f"tr_{b}"], save[f"te_{b}"] = tr, te
    np.savez(out, y=yi, block=block, scored=scored, test_deep=test, **save)
    acc = balanced_accuracy_score(yi[scored], test[scored].argmax(1))
    print(Path(out).stem, f"deep {100 * acc:.1f}% (chance {100 / C:.1f}) {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    tag, t0, t1, rest, maxblock, subs = TASKS[sys.argv[1]]
    outdir = Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(Path(sys.argv[2]) / "sub-*.npz"))):
        out = outdir / f"{tag}_{Path(f).stem}.npz"
        if (subs is None or Path(f).stem in subs) and not out.exists():
            run(f, t0, t1, rest, maxblock, out)
    print("DEEP_DONE", tag, flush=True)
