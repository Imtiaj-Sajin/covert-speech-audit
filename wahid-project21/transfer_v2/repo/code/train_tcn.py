"""Train and evaluate the confound-invariant decoder on the silent-naming window (split S2).

For each participant and each held-out block (leave-one-block-out):
  1. FoldPrep (bad channels, robust scaling, rejection) fitted on training blocks;
  2. articulation subspace (overt vs silent) fitted on training trials and projected out;
  3. if lam_carry > 0: frozen picture and action encoders trained on the training trials;
  4. decoder trained with object loss, GRL run/position heads and the HSIC carryover penalty,
     early stopping on an inner validation block taken from the training blocks.

Usage:
    python code/train_tcn.py derivatives/epochs --lam-run 0.3 --lam-tau 0.3 --lam-carry 0.3 \
        --seeds 0 1 2 3 4 --out results/tcn_full.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

import articulation as ar
import folds
import model as M

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SFREQ = 200.0
SHIFT = 10            # +-50 ms time-shift augmentation, in samples
MAX_EPOCHS = 150
PATIENCE = 20
WARMUP_EPOCHS = 20    # adversarial weights ramp up from zero
BATCH = 48
CFG = dict(dropout=0.25, lr=1e-3, wd=1e-2, augment=False, arch="eegnet")  # overridden from the command line


def window_padded(X, times, name, pad):
    t0, t1 = folds.WINDOWS[name]
    i0 = np.searchsorted(times, t0) - pad
    i1 = np.searchsorted(times, t1) + pad
    i0, i1 = max(i0, 0), min(i1, X.shape[-1])
    return X[..., i0:i1]


def balanced_batches(y, rng, batch=BATCH):
    """Yield index batches with roughly equal numbers of each object."""
    classes = np.unique(y)
    per = max(batch // len(classes), 1)
    pools = {c: rng.permutation(np.flatnonzero(y == c)) for c in classes}
    n_batches = int(np.ceil(len(y) / batch))
    for i in range(n_batches):
        idx = np.concatenate([np.resize(pools[c], (i + 1) * per)[i * per:(i + 1) * per]
                              for c in classes])
        yield rng.permutation(idx)


def augment(xb, gen, n_out):
    """Random crop (time shift), sensor dropout and small additive noise."""
    T = xb.shape[-1]
    start = torch.randint(0, T - n_out + 1, (1,), generator=gen).item()
    xb = xb[..., start:start + n_out]
    drop = (torch.rand(xb.shape[0], xb.shape[1], 1, generator=gen) > 0.1).to(xb.device)
    noise = 0.05 * torch.randn(xb.shape, generator=gen).to(xb.device)
    return xb * drop + noise


def center(x, n_out):
    s = (x.shape[-1] - n_out) // 2
    return x[..., s:s + n_out]


def batched(fn, X, bs=256):
    """Run fn on X in mini-batches on the GPU and concatenate the outputs on the CPU."""
    return torch.cat([fn(X[i:i + bs].to(DEV)).cpu() for i in range(0, len(X), bs)])


def train_encoder_only(X, y, seed, n_out):
    """Frozen helper encoder for one window (object loss only), used by the carryover penalty."""
    return train_model(X, y, None, None, None, seed, n_out, lam_run=0, lam_tau=0, lam_carry=0,
                       carry=None)[0].encoder.eval()


def train_model(X, y, run, tau, val_mask, seed, n_out, lam_run, lam_tau, lam_carry, carry):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    gen = torch.Generator().manual_seed(seed)
    n_runs = int(run.max()) + 1 if run is not None else 1
    net = M.ConfoundInvariantDecoder(X.shape[1], CFG.get("n_classes", 6), n_runs, 5, arch=CFG["arch"],
                                **({"n_times": n_out} if CFG["arch"] != "tcn" else {}), **CFG.get("enc_kw", {}),
                                dropout=CFG["dropout"]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])

    if val_mask is None:  # helper encoders: hold out a random 15% for early stopping
        val_mask = np.zeros(len(y), bool)
        val_mask[rng.choice(len(y), max(len(y) // 7, 6), replace=False)] = True
    tr = np.flatnonzero(~val_mask)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    n_val = CFG.get("n_val_eval") or int(val_mask.sum())  # multi-step: validate on silent only
    Xv = center(Xt[val_mask][:n_val], n_out)
    yv = yt[val_mask][:n_val].to(DEV)

    best, best_state, wait = -np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        ramp = min(1.0, epoch / WARMUP_EPOCHS)
        net.train()
        for idx in balanced_batches(y[tr], rng):
            b = tr[idx]
            xb = augment(Xt[b].to(DEV), gen, n_out) if CFG["augment"] else center(Xt[b], n_out).to(DEV)
            yb = yt[b].to(DEV)
            z, logit, r_logit, t_logit = net(xb, ramp * lam_run, ramp * lam_tau)
            loss = F.cross_entropy(logit, yb)
            if run is not None and lam_run > 0:
                loss = loss + F.cross_entropy(r_logit, torch.tensor(run[b], device=DEV))
            if tau is not None and lam_tau > 0:
                loss = loss + F.cross_entropy(t_logit, torch.tensor(tau[b], device=DEV))
            if carry is not None and lam_carry > 0:
                # conditional penalty (class residuals) or, for the ablation, raw embeddings
                pen = sum(M.hsic(z, u[b].to(DEV) if CFG.get("carry_uncond")
                                 else M.class_residual(u[b].to(DEV), yb)) for u in carry)
                loss = loss + ramp * lam_carry * pen
            opt.zero_grad()
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            logit = batched(lambda x: net(x)[1], Xv).to(DEV)
            v_loss = F.cross_entropy(logit, yv).item()
            v_acc = balanced_accuracy_score(yv.cpu(), logit.argmax(1).cpu())
        score = v_acc - 0.01 * v_loss
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net.eval(), epoch + 1, best


@torch.no_grad()
def embed(encoder, X, n_out):
    return batched(encoder, center(torch.tensor(X, dtype=torch.float32), n_out))


NESTED_GRID = (0.0, 0.1, 0.3, 1.0)


@torch.no_grad()
def probe_embedding(net, X, run, tau, n_out):
    """Linear probes on the frozen embedding of the training trials: how well can block and
    within-block position be read out? (5-fold cross-validated balanced accuracy and chance.)"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    z = batched(net.encoder, center(torch.tensor(X), n_out)).numpy()
    out = {}
    for name, lab in (("run", run), ("tau", tau)):
        pred = cross_val_predict(LogisticRegression(max_iter=2000), z, lab, cv=5)
        out[f"probe_{name}"] = balanced_accuracy_score(lab, pred)
        out[f"chance_{name}"] = 1 / len(np.unique(lab))
    return out


def run_participant(d, args, seed):
    y_all = d["y"] - d["y"].min()
    CFG["n_classes"] = int(y_all.max()) + 1
    t0, t1 = folds.WINDOWS[args.window]
    times, n_out = d["times"], int(round((t1 - t0) * SFREQ))
    preds, rows = np.full(len(y_all), -1), []
    blocks = np.unique(d["block"])
    for b in getattr(args, "only_blocks", None) or blocks:
        tr, te = d["block"] != b, d["block"] == b
        prep = folds.FoldPrep().fit(folds.window(d["X"][tr], times, "silent"))
        W = {}
        for name in folds.WINDOWS:
            if name != "baseline":
                W[name] = window_padded(d["X"], times, name, SHIFT)
        Xs_tr, k_tr = prep.transform(W[args.window][tr])
        Xs_te, k_te = prep.transform(W[args.window][te])

        k_art = 0
        if not args.no_artic:
            if "X_overt" in d:  # separate overt trials (e.g. pronounced condition), training blocks only
                Wo = window_padded(d["X_overt"], times, args.window, SHIFT)[d["block_overt"] != b]
            else:
                Wo = W["overt"][tr]
            Xo, ko = prep.transform(center(Wo, n_out))
            asp = ar.ArticulationSubspace(n_perm=100, seed=seed).fit(
                Xo[ko], center(Xs_tr, n_out)[k_tr])
            k_art = asp.k
            Xs_tr, Xs_te = asp.transform(Xs_tr), asp.transform(Xs_te)

        tr_idx = np.flatnonzero(tr)[k_tr]
        y_tr = y_all[tr_idx]
        if args.train_windows:  # multi-step training: same object label for every chosen step
            extra = []
            for name in args.train_windows:
                if name == args.window:
                    continue
                Xw, kw = prep.transform(W[name][tr])
                Xw = Xw[k_tr]
                extra.append(asp.transform(Xw) if not args.no_artic else Xw)
            reps = 1 + len(extra)
            parts = [Xs_tr[k_tr]] + extra
            L = min(x.shape[-1] for x in parts)
            Xs_tr = np.concatenate([center(x, L) for x in parts])
            Xs_te = center(Xs_te, L)
            k_tr_full = np.ones(len(Xs_tr), bool)
        blk_tr = d["block"][tr_idx]
        run_map = {v: i for i, v in enumerate(np.unique(blk_tr))}
        run_tr = np.array([run_map[v] for v in blk_tr])
        if len(blocks) > 3:
            val_block = blocks[(np.searchsorted(blocks, b) + 1) % len(blocks)]
            val_mask = blk_tr == val_block
        else:  # too few blocks to hold one out: random 15% of training trials for early stopping
            val_mask = np.zeros(len(blk_tr), bool)
            val_mask[np.random.RandomState(seed).choice(len(blk_tr), len(blk_tr) * 15 // 100,
                                                        replace=False)] = True

        carry = None
        if args.lam_carry > 0:
            carry = []
            sources = [str(w) for w in d["carry_windows"]] if "carry_windows" in d else ["picture", "action"]
            for name in sources:
                Xw, _ = prep.transform(W[name][tr])
                Xw = Xw[k_tr]
                if not args.no_artic:
                    Xw = asp.transform(Xw)
                enc = train_encoder_only(Xw, y_tr, seed + 100, n_out)
                carry.append(embed(enc, Xw, n_out))

        if args.train_windows:
            y_tr, run_tr = np.tile(y_tr, reps), np.tile(run_tr, reps)
            tau_tr, val_mask = np.tile(d["tau"][tr_idx], reps), np.tile(val_mask, reps)
            X_fit = Xs_tr
        else:
            tau_tr, X_fit = d["tau"][tr_idx], Xs_tr[k_tr]
        CFG["n_val_eval"] = int(val_mask[:len(val_mask) // reps].sum()) if args.train_windows else None
        lam_sel = None
        if args.nested:
            # nested selection: one weight for all active terms, chosen on the inner validation block
            best_fit = None
            for lam in NESTED_GRID:
                lams = [lam if v > 0 else 0.0 for v in (args.lam_run, args.lam_tau, args.lam_carry)]
                fit = train_model(X_fit, y_tr, run_tr, tau_tr, val_mask, seed, n_out, *lams, carry)
                if best_fit is None or fit[2] > best_fit[0][2]:
                    best_fit = (fit, lam)
            (net, n_ep, _), lam_sel = best_fit
        else:
            net, n_ep, _ = train_model(X_fit, y_tr, run_tr, tau_tr, val_mask, seed, n_out,
                                       args.lam_run, args.lam_tau, args.lam_carry, carry)
        probe = {}
        if args.probe:
            probe = probe_embedding(net, Xs_tr[k_tr], run_tr[:k_tr.sum()], d["tau"][tr_idx], n_out)
        with torch.no_grad():
            logit = batched(lambda x: net(x)[1], center(torch.tensor(Xs_te[k_te]), n_out))
        p = np.full(te.sum(), -1)
        p[k_te] = logit.argmax(1).cpu().numpy()
        preds[te] = p
        if args.save_ckpt:  # weights plus everything needed to apply them to new data
            args.save_ckpt.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": net.state_dict(), "arch": CFG["arch"], "n_classes": CFG["n_classes"],
                        "enc_kw": CFG.get("enc_kw", {}),
                        "n_runs": int(run_tr.max()) + 1, "window": folds.WINDOWS[args.window],
                        "sfreq": SFREQ, "n_out": n_out, "good_channels": prep.good,
                        "center": prep.center, "scale": prep.scale, "reject_threshold": prep.threshold,
                        "projector": asp.projector if not args.no_artic else None,
                        "held_out_block": int(b), "seed": seed, "lam_selected": lam_sel,
                        "lams": (args.lam_run, args.lam_tau, args.lam_carry)},
                       args.save_ckpt / f"{CFG['sub']}_seed{seed}_block{int(b)}.pt")
        rows.append(dict(block=int(b), k_artic=k_art, epochs=n_ep, n_train=int(k_tr.sum()),
                         lam_selected=lam_sel, **probe))
    ok = preds >= 0
    return balanced_accuracy_score(y_all[ok], preds[ok]), int(ok.sum()), rows, preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epochs", type=Path)
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--lam-run", type=float, default=0.0)
    parser.add_argument("--lam-tau", type=float, default=0.0)
    parser.add_argument("--lam-carry", type=float, default=0.0)
    parser.add_argument("--no-artic", action="store_true")
    parser.add_argument("--train-windows", nargs="*", default=[],
                        help="also train on these steps (tested on --window only)")
    parser.add_argument("--window", default="silent", choices=["picture", "action", "silent", "overt"],
                        help="target window (non-silent windows are positive controls)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, default=Path("results/tcn.csv"))
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--nested", action="store_true", help="select loss weight on inner block")
    parser.add_argument("--probe", action="store_true", help="linear probes for block/position")
    parser.add_argument("--carry-uncond", action="store_true", help="ablation: unconditional penalty")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="directory for fold checkpoints")
    parser.add_argument("--mc-layers", type=int, default=4, help="megconformer: Conformer blocks")
    parser.add_argument("--mc-dim", type=int, default=144, help="megconformer: model width")
    parser.add_argument("--mc-heads", type=int, default=4, help="megconformer: attention heads")
    parser.add_argument("--arch", default="eegnet", choices=["tcn", "eegnet", "megconformer", "shallow", "conformer", "atcnet", "deep4"])
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    CFG.update(dropout=args.dropout, lr=args.lr, wd=args.wd, augment=args.augment,
               arch=args.arch, carry_uncond=args.carry_uncond,
               enc_kw=dict(layers=args.mc_layers, d_model=args.mc_dim, heads=args.mc_heads)
               if args.arch == "megconformer" else {})

    rows = []
    for path in sorted(args.epochs.glob("sub-*.npz")):
        if args.subjects and path.stem.replace("sub-", "") not in args.subjects:
            continue
        d = folds.load(path)
        CFG["sub"] = path.stem
        if "win_names" in d:  # dataset-specific windows (external validation datasets)
            folds.WINDOWS.clear()
            folds.WINDOWS.update({str(n): tuple(v) for n, v in zip(d["win_names"], d["win_bounds"])})
        for seed in args.seeds:
            t = time.time()
            ba, n_kept, fold_rows, preds = run_participant(d, args, seed)
            ks = [r["k_artic"] for r in fold_rows]
            rows.append(dict(participant=path.stem, window=args.window, arch=args.arch,
                             train_windows="+".join(args.train_windows), seed=seed, balanced_acc=ba,
                             n_kept=n_kept,
                             lam_run=args.lam_run, lam_tau=args.lam_tau, lam_carry=args.lam_carry,
                             artic=not args.no_artic, k_artic_mean=np.mean(ks),
                             nested=args.nested, carry_uncond=args.carry_uncond,
                             **{k: np.nanmean([r[k] for r in fold_rows if r.get(k) is not None])
                                for k in ("lam_selected", "probe_run", "chance_run", "probe_tau",
                                          "chance_tau") if any(r.get(k) is not None for r in fold_rows)},
                             minutes=(time.time() - t) / 60))
            np.save(args.out.with_suffix("") .as_posix() + f"_{path.stem}_seed{seed}_pred.npy", preds)
            print(f"{path.stem} {args.window} seed={seed} BA={ba:.3f} kept={n_kept} k_artic={np.mean(ks):.1f} "
                  f"({rows[-1]['minutes']:.1f} min)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
