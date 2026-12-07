"""CBraMod on BCI Competition 2020 Track 3, with the authors' model and Trainer (external/CBraMod, unchanged).

Data: NEMAR EDF export (data_bcic/raw), processed as their preprocessing_speech.py: last 768 samples,
FFT resample to 600, (64,3,200), /100. All participants pooled, their train/val/test split, seed 3407,
50 epochs, batch 64. Reported: authors' rule (best validation kappa), P2 (last epoch), P1 (best pooled test epoch; ours, not theirs).
One recording session, so no held-out-session protocol here.

    python repo/code/forward_k_cbramod.py data_bcic/raw/raw repo/results/forward/k_cbramod_bcic.csv [--smoke]
"""
import argparse
import copy
import glob
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "CBraMod"))

import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from finetune_trainer import Trainer
from models import model_for_speech

def setup_seed(seed):                  # copied from their finetune_main.py (importing it needs lmdb)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


src, out, smoke = sys.argv[1], Path(sys.argv[2]), "--smoke" in sys.argv
diag = "--diag-filter" in sys.argv
demean = "--diag-demean" in sys.argv  # DIAGNOSTIC: only the mean of the used 768 samples removed, per trial and channel
assert not (diag and demean)
seed = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--seed=")), 3407))   # DIAGNOSTIC, not the reproduction: assumed filter, see below
p = argparse.Namespace(seed=seed, cuda=0, epochs=1 if smoke else 50, batch_size=64, lr=1e-4, weight_decay=5e-2,
                       optimizer="AdamW", clip_value=1, dropout=0.1, classifier="all_patch_reps",
                       downstream_dataset="BCIC2020-3", num_of_classes=5, label_smoothing=0.1, multi_lr=True,
                       frozen=False, use_pretrained_weights=True,
                       foundation_dir=str(ROOT / "external/CBraMod/pretrained_weights/pretrained_weights.pth"),
                       model_dir=str(out.parent / "k_cbramod_models"))
files = sorted(glob.glob(str(Path(src) / "sub-*.npz")))
assert len(files) == 15, len(files)
X, y, split, sub = [], [], [], []
for i, f in enumerate(files):
    d = np.load(f)
    raw = d["X"].astype(np.float64)
    if diag:  # ASSUMED (not stated for Track 3 in Jeong 2022), fixed before the run: per epoch, zero phase,
        # 0.5 Hz 4th-order Butterworth high-pass and notches (Q=30) at 60 and 120 Hz, sampling rate 256 Hz
        raw = signal.sosfiltfilt(signal.butter(4, 0.5, "highpass", fs=256, output="sos"), raw, axis=2)
        for f0 in (60, 120):
            raw = signal.filtfilt(*signal.iirnotch(f0, 30, fs=256), raw, axis=2)
    if demean:
        raw = raw[:, :, -768:] - raw[:, :, -768:].mean(2, keepdims=True)
    x = signal.resample(raw[:, :, -768:], 600, axis=2).astype(np.float32).reshape(-1, 64, 3, 200) / 100
    X.append(x), y.append(d["y"]), split.append(d["split"]), sub.append(np.full(len(x), i))
X, y, split, sub = (np.concatenate(v) for v in (X, y, split, sub))
y = y.astype(np.int64)
assert [(split == k).sum() for k in range(3)] == [4500, 750, 750]
print("amplitude sd after /100:", float(X.std()), flush=True)


def loader(k):
    m = np.flatnonzero(split == k)
    if smoke:
        m = m[::35 if k == 0 else 5]
    return DataLoader(TensorDataset(torch.from_numpy(X[m]), torch.from_numpy(y[m])), batch_size=64, shuffle=k == 0)


setup_seed(p.seed)
torch.cuda.set_device(0)
trainer = Trainer(p, {"train": loader(0), "val": loader(1), "test": loader(2)}, model_for_speech.Model(p))
te = np.flatnonzero(split == 2)


def predict(model):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[b]).cuda()).argmax(1).cpu().numpy()
                               for b in np.array_split(te, 15)])


final, best = {}, {"score": -1.0}
validate = trainer.val_eval.get_metrics_for_multiclass


def validate_and_keep(model):          # records only: training and their epoch selection are unchanged
    final["state"] = copy.deepcopy(model.state_dict())
    pred = predict(model)              # no random numbers are drawn in eval mode
    score = balanced_accuracy_score(y[te], pred)
    if score > best["score"]:
        best.update(score=score, pred=pred)
    return validate(model)


trainer.val_eval.get_metrics_for_multiclass = validate_and_keep
trainer.train_for_multiclass()
preds = {"authors' rule (val-selected)": predict(trainer.model)}
trainer.model.load_state_dict(final["state"])
preds["P2 final epoch"] = predict(trainer.model)
preds["P1 best test epoch (common practice; not the authors' rule)"] = best["pred"]   # one epoch, pooled test

rows = []
for rule, pred in preds.items():
    ok = pred == y[te]
    for i, f in enumerate(files):
        m = sub[te] == i
        rows.append(dict(participant=Path(f).stem, rule=rule, balanced_acc=balanced_accuracy_score(y[te][m], pred[m])))
    per = np.array([r["balanced_acc"] for r in rows if r["rule"] == rule])
    print(f"{rule}: pooled balanced acc {100 * balanced_accuracy_score(y[te], pred):.2f} | participant mean "
          f"{100 * per.mean():.2f} | above chance {(per > 0.2).sum()}/15 | pooled binomial p "
          f"{binomtest(int(ok.sum()), len(ok), 0.2, alternative='greater').pvalue:.3g}", flush=True)
if not smoke:
    pd.DataFrame(rows).to_csv(out, index=False)
    code = dict(zip(preds, ("R", "P2", "P1")))
    table = [dict(claim=1, participant=r["participant"], protocol=code[r["rule"]], acc=r["balanced_acc"]) for r in rows]
    table += [dict(claim=1, participant="pooled", protocol=code[k], acc=balanced_accuracy_score(y[te], v))
              for k, v in preds.items()]
    repro = out.parents[1] / "repro" / ("cbramod_diag_filter.csv" if diag else "cbramod_diag_demean.csv" if demean else "cbramod.csv" if seed == 3407 else f"cbramod_seed{seed}.csv")
    repro.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).assign(metric="acc_5way").to_csv(repro, index=False)
print("CBRAMOD_DONE")
