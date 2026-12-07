"""Copy of benchmark_run.py that also saves per-fold validation and test logits in <out dir>/proba/.

Decoder benchmark: braindecode task models and EEG foundation models (docs/benchmark_plan.md).

Same conditions and held-out blocks as AlignEEG (code/aligneeg.py). Per held-out block: robust
per-channel scaling, bad channels and rejection fitted on the training blocks (folds.FoldPrep, no
alignment; bad channels are set to zero so that every fold has the full channel set); the last training
block is the validation block for early stopping; the held-out block is scored once, on the trials kept
by the rejection (as AlignEEG). One recipe for all models: AdamW, batch 32, lr 1e-3 (task) or 1e-4
(foundation, full fine-tuning), weight decay 1e-2, cross-entropy, at most 100 epochs, patience 15 on
validation balanced accuracy, seed 0.

Foundation models get their pretraining sampling rate and channel set (by name); see FOUNDATION_SETUP.
Rows are appended to --out as they finish; a rerun skips (model, participant) pairs already there.

    python code/benchmark_run.py derivatives/epochs --onset 0 --full 0,2 --tag meg_picture --models task
"""
import argparse
import copy
import importlib
import time
from pathlib import Path

import braindecode.models as bm
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from sklearn.metrics import balanced_accuracy_score

import benchmark_models as B
import folds

DEV = "cuda"
BATCH, MAX_EPOCHS, PATIENCE = 32, 100, 15
TIME_LIMIT = 3600  # s per model and participant (plan amendment of 2026-11-26)


class TimeLimit(Exception):
    pass
LR_TASK, LR_FOUNDATION, WD = 1e-3, 1e-4, 1e-2
MEMORY = ("MemoryError", "out of memory", "paging file", "CUBLAS_STATUS", "AcceleratorError")  # resources, not the model

_BENDR = importlib.import_module(bm.BENDR.__module__)
_LABRAM = importlib.import_module(bm.Labram.__module__)
_JEPA = importlib.import_module(bm.SignalJEPA.__module__)
TEN_TWENTY = [{"T5": "P7", "T6": "P8"}.get(c, c) for c in _BENDR.BENDR_CHANNEL_ORDER[:-1]]  # 19 electrodes
# name -> (braindecode class, hub weights, sampling rate, channel rule)
FOUNDATION_SETUP = {
    "Labram": ("Labram", "braindecode/labram-pretrained", 200.0, "labram"),
    "CBraMod": ("CBraMod", "braindecode/cbramod-pretrained", 200.0, "positions"),
    "EEGPT": ("EEGPT", "braindecode/eegpt-pretrained", 256.0, "positions_upper"),
    "BIOT": ("InterpolatedBIOT", "braindecode/biot-pretrained-six-datasets-18chs", 200.0, "positions"),
    "BENDR": ("BENDR", "braindecode/braindecode-bendr", 256.0, "bendr"),
    "SignalJEPA": ("SignalJEPA_Contextual", "braindecode/signal-jepa", 128.0, "jepa"),
    "EEGDINO": ("EEGDINO", "braindecode/eegdino-small-pretrained", 200.0, "ten_twenty"),
}
NOT_APPLICABLE = {"CodeBrain": "the published checkpoint fixes 30-s inputs; the conditions are 2 s"}


def channel_setup(rule, names):
    """Indices into names, chs_info and forward keyword arguments for one foundation model."""
    up = [str(n).upper() for n in names]
    has_pos = [i for i, d in enumerate(B.chs_info_eeg(names)) if np.any(d["loc"][:3])]
    if rule == "labram":
        order = {c.upper() for c in _LABRAM.LABRAM_CHANNEL_ORDER}
        idx = [i for i, n in enumerate(up) if n in order]
        return idx, B.chs_info_eeg([names[i] for i in idx]), {"ch_names": [up[i] for i in idx]}
    if rule in ("positions", "positions_upper"):
        info = B.chs_info_eeg([names[i] for i in has_pos])
        if rule == "positions_upper":
            info = [dict(d, ch_name=d["ch_name"].upper()) for d in info]
        return has_pos, info, {}
    if rule == "jepa":
        known = {d["ch_name"].upper() for d in _JEPA._PRETRAIN_CHS_INFO}
        idx = [i for i, n in enumerate(up) if n in known]
        return idx, B.chs_info_eeg([names[i] for i in idx]), {}
    if rule in ("ten_twenty", "bendr"):
        idx = [up.index(c.upper()) for c in TEN_TWENTY]  # raises if an electrode is missing
        info = _BENDR._BENDR_TARGET_CHS_INFO if rule == "bendr" else B.chs_info_eeg([names[i] for i in idx])
        return idx, info, {}
    raise ValueError(rule)


def resample(X, sf_from, sf_to):
    if abs(sf_from - sf_to) < 1e-6:
        return X
    from fractions import Fraction
    f = Fraction(sf_to / sf_from).limit_denominator(100)
    return resample_poly(X, f.numerator, f.denominator, axis=-1).astype(np.float32)


def scale_channel(X, ref):
    """BENDR's relative-amplitude channel (dn3 To1020): trial range over the largest training range, in [-1, 1]."""
    r = X.max(axis=(1, 2)) - X.min(axis=(1, 2))
    s = 2 * (np.minimum(r / ref, 1.0) - 0.5)
    return np.repeat(s[:, None, None], X.shape[-1], axis=2).astype(np.float32)


def logits(net, x, fwd):
    out = net(x, **fwd)
    if isinstance(out, (tuple, list)):
        out = out[0]
    while out.dim() > 2:
        out = out.mean(-1)
    return out


@torch.no_grad()
def all_logits(net, X, fwd):
    net.eval()
    return np.concatenate([logits(net, torch.from_numpy(X[i:i + 256]).to(DEV), fwd).float().cpu().numpy()
                           for i in range(0, len(X), 256)])


@torch.no_grad()
def predict(net, X, fwd):
    net.eval()
    out = [logits(net, torch.from_numpy(X[i:i + 256]).to(DEV), fwd).argmax(1).cpu().numpy()
           for i in range(0, len(X), 256)]
    return np.concatenate(out) if out else np.array([], int)


def train(net, Xtr, ytr, Xva, yva, lr, fwd, deadline):
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=WD)
    xt, yt = torch.from_numpy(Xtr).to(DEV), torch.from_numpy(ytr).long().to(DEV)
    best, state, wait, ep = -1.0, copy.deepcopy(net.state_dict()), 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        if time.time() > deadline:
            raise TimeLimit(f"did not finish within {TIME_LIMIT // 60} min")
        net.train()
        for b in np.array_split(rng.permutation(len(xt)), max(1, int(np.ceil(len(xt) / BATCH)))):
            if len(b) < 2:  # batch norm needs two trials
                continue
            if time.time() > deadline:
                raise TimeLimit(f"did not finish within {TIME_LIMIT // 60} min")
            b = torch.from_numpy(b).to(DEV)
            loss = F.cross_entropy(logits(net, xt[b], fwd), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = balanced_accuracy_score(yva, predict(net, Xva, fwd))
        if acc > best:
            best, state, wait = acc, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(state)
    return net, ep


def timed_out(tag):
    """Models that hit the time limit for any participant of this condition (all participant groups)."""
    out = set()
    for f in Path("results/bench").glob(f"{tag}*.csv"):
        if "classical" in f.name:
            continue
        d = pd.read_csv(f)
        if "status" in d:
            out |= set(d.loc[d.status == "time limit", "model"])
    return out


def run_model(model, d, X, y, sf, n_cls, saved):
    """Leave-one-block-out predictions of one model for one participant."""
    names = list(d["ch_names"])
    found = model in FOUNDATION_SETUP
    if found:
        cls, hub, sf_m, rule = FOUNDATION_SETUP[model]
        idx, chs_info, fwd = channel_setup(rule, names)
    else:
        cls, sf_m, idx, fwd = model, sf, list(range(X.shape[1])), {}
        chs_info = B.chs_info_eeg(names) if d.get("eeg", False) else None
    pred, epochs = np.full(len(y), -1), []
    deadline = time.time() + TIME_LIMIT
    for b in np.unique(d["block"]):
        train_m = d["block"] != b
        prep = folds.FoldPrep().fit(X[train_m])
        Xg, keep = prep.transform(X)
        Xs = np.zeros(X.shape, np.float32)
        Xs[:, prep.good] = Xg
        Xs = resample(Xs[:, idx], sf, sf_m)
        if model == "BENDR":
            ref = float(np.max(Xs[train_m].max(axis=(1, 2)) - Xs[train_m].min(axis=(1, 2))))
            Xs = np.concatenate([Xs, scale_channel(Xs, ref)], axis=1)
        val_b = max(c for c in np.unique(d["block"]) if c != b)
        tr = train_m & (d["block"] != val_b) & keep
        va = (d["block"] == val_b) & keep
        te = (d["block"] == b) & keep
        n_ch, n_t = Xs.shape[1:]
        if found:
            net = B.build_class(cls, hub, n_ch, n_cls, n_t, sf_m, chs_info)
        else:
            net = B.build(cls, n_ch, n_cls, n_t, sf_m, chs_info)
        net = net.to(DEV)
        net, ep = train(net, Xs[tr], y[tr], Xs[va], y[va], LR_FOUNDATION if found else LR_TASK, fwd, deadline)
        pred[te] = predict(net, Xs[te], fwd)
        k = f"fold{len(epochs)}_"
        saved[k + "test_block"], saved[k + "val_block"] = b, val_b
        for part, m in (("test", te), ("val", va)):
            if m.any():
                saved[k + part + "_idx"] = np.flatnonzero(m)
                saved[k + part + "_y"] = y[m]
                saved[k + part + "_logits"] = all_logits(net, Xs[m], fwd)
        epochs.append(ep)
        n_params = sum(p.numel() for p in net.parameters())
        del net
        torch.cuda.empty_cache()
    return pred, float(np.mean(epochs)), n_params


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--onset", type=float, required=True)
    ap.add_argument("--full", required=True, help="condition window, start,end in s relative to the onset")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--models", default="task", help="task, foundation, or a comma-separated list")
    ap.add_argument("--eeg", action="store_true", help="scalp EEG: pass standard 10-05 positions to the models")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--subs", help="comma-separated participants (default: all)")
    ap.add_argument("--mem-fraction", type=float, help="cap on the share of GPU memory (optional)")
    a = ap.parse_args()
    out = a.out or Path(f"results/bench/{a.tag}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.models == "task":
        models = B.task_models()
    elif a.models == "foundation":
        models = list(FOUNDATION_SETUP) + list(NOT_APPLICABLE)
    else:
        models = a.models.split(",")
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["participant", "model"])
    done_keys = set(zip(done.participant, done.model))
    w0, w1 = (float(v) for v in a.full.split(","))
    torch.set_num_threads(2)
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    for p in sorted(a.epochs.glob("sub-*.npz")):
        if a.subs and p.stem not in a.subs.split(","):
            continue
        d = folds.load(p)
        d["eeg"] = a.eeg
        y = (d["y"] - d["y"].min()).astype(np.int64)
        rel = d["times"] - a.onset
        sel = (rel >= w0 - 1e-9) & (rel < w1 - 1e-9)
        X = d["X"][..., sel].astype(np.float32)
        sf = 1.0 / np.median(np.diff(d["times"]))
        n_cls = len(np.unique(y))
        preds_path = out.parent / "preds" / f"{a.tag}_{p.stem}.npz"
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        for model in models:
            if (p.stem, model) in done_keys:
                continue
            row = dict(participant=p.stem, model=model, family="foundation" if model in FOUNDATION_SETUP or
                       model in NOT_APPLICABLE else "task")
            t = time.time()
            if model in timed_out(a.tag):  # plan amendment 2: one timeout per condition, then skipped
                row.update(status="time limit", reason=f"skipped: exceeded {TIME_LIMIT // 60} min for an earlier "
                                                       "participant of this condition")
            elif model in NOT_APPLICABLE:
                row.update(status="not applicable", reason=NOT_APPLICABLE[model])
            else:
                try:
                    saved = {}
                    pred, ep, n_params = run_model(model, d, X, y, sf, n_cls, saved)
                    proba = out.parent / "proba" / f"{a.tag}_{model}_{p.stem}.npz"
                    proba.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(proba, **saved)
                    ok = pred >= 0
                    row.update(status="ok", balanced_acc=balanced_accuracy_score(y[ok], pred[ok]), epochs=ep,
                               n_params=n_params)
                    old = dict(np.load(preds_path)) if preds_path.exists() else {}
                    old[model] = pred
                    np.savez(preds_path, **old)
                except Exception as e:  # noqa: BLE001  (input size or montage requirements)
                    torch.cuda.empty_cache()
                    if any(m in f"{type(e).__name__}: {e}" for m in MEMORY):  # not recorded; a rerun retries it
                        print(a.tag, p.stem, model, "skipped, out of memory (retried on rerun)", flush=True)
                        continue
                    status = "time limit" if isinstance(e, TimeLimit) else "not applicable"
                    row.update(status=status, reason=f"{type(e).__name__}: {str(e)[:150]}")
            row["seconds"] = round(time.time() - t, 1)
            print(a.tag, p.stem, model, row["status"], round(100 * row.get("balanced_acc", np.nan), 1),
                  row.get("reason", ""), row["seconds"], "s", flush=True)
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(out, index=False)
    print("BENCH_DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
