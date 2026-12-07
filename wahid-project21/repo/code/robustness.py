"""Confound-robustness test of the decoder components (semi-synthetic, picture step).

The picture step carries a real object code. A shortcut confound is planted that predicts the object
in the training blocks but misleads in the held-out block, and held-out accuracy is compared with
and without the component designed to remove that confound. Leave-one-block-out, real MEG data.

A  articulation: a muscle-like component along a random spatial pattern `a` is added to the overt
   window of every trial (so the articulation subspace can find it); in the picture window `a`
   carries an object-specific waveform. In the held-out block the object-to-waveform mapping is a
   derangement. Conditions: clean / confound, plain / confound + articulation projection.
B  drift: training blocks alternately keep objects 0-2 or 3-5 and each gets its own offset pattern
   (so the block identifies half of the objects); held-out trials get the pattern of a training
   block of the opposite half. Conditions: clean (same subsampling) / confound, plain / confound +
   run adversary (lambda 0.3 and 1).
C  carryover: an object-specific waveform along a random spatial pattern `a` is added to the action
   window (the penalty's source, which holds no decodable object code of its own) and carried over
   into the picture window of the same trial. In the held-out block the object-to-waveform mapping
   is a derangement. The amplitude is either trial-specific (uniform 0-2, shared by source and
   target: what the conditional penalty targets) or constant (shared object information, which the
   penalty leaves alone by design and check C2 should flag). Conditions: clean / confound, plain /
   confound + carryover penalty (lambda 0.3 to 100, as HSIC values are small). amp_r2 is the held-out R2 of the trial amplitude
   read from the embedding; c2_* is LDA transfer from the source to the target, with the mapping kept
   in the held-out block, without and with the planted carryover.

    python code/robustness.py derivatives/epochs --test A --seeds 0 1 2 --out results/robust_A.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeCV
from sklearn.metrics import balanced_accuracy_score, r2_score

import articulation as ar
import folds
import train_tcn as T

AMP = 3.0  # confound amplitude in robustly scaled units (unit-norm spatial pattern)


def smooth_wave(rng, n):
    w = np.convolve(rng.randn(n + 40), np.hanning(41), mode="valid")[:n]
    return (w - w.mean()) / w.std()


def predict(net, X, n_out):
    with torch.no_grad():
        logit = T.batched(lambda x: net(x)[1], T.center(torch.tensor(X), n_out))
    return logit.argmax(1).cpu().numpy()


def run_fold(d, b, seed, test, rng):
    times, y_all = d["times"], d["y"] - d["y"].min()
    t0, t1 = folds.WINDOWS["picture"]
    n_out = int(round((t1 - t0) * T.SFREQ))
    tr, te = d["block"] != b, d["block"] == b
    prep = folds.FoldPrep().fit(folds.window(d["X"][tr], times, "silent"))
    Wp = T.window_padded(d["X"], times, "picture", T.SHIFT)
    Ws = T.window_padded(d["X"], times, "silent", T.SHIFT)
    Wo = T.window_padded(d["X"], times, "overt", T.SHIFT)
    Xp, kp = prep.transform(Wp)
    Xs, _ = prep.transform(Ws)
    Xo, _ = prep.transform(Wo)
    keep_tr, keep_te = tr & kp, te & kp
    n_ch, L = Xp.shape[1], Xp.shape[-1]
    blk = d["block"]
    blocks_tr = np.unique(blk[tr])
    val_block = blocks_tr[(np.searchsorted(blocks_tr, b)) % len(blocks_tr)]
    out = []

    def fit_eval(Xtr, ytr, runtr, Xte, yte, lam_run=0.0, label="", k=None):
        run_map = {v: i for i, v in enumerate(np.unique(runtr))}
        r = np.array([run_map[v] for v in runtr])
        val = runtr == val_block
        T.CFG["n_classes"], T.CFG["n_val_eval"] = 6, None
        net, _, _ = T.train_model(Xtr, ytr, r, np.zeros(len(ytr), int), val, seed, n_out,
                                  lam_run, 0.0, 0.0, None)
        p = predict(net, Xte, n_out)
        out.append(dict(condition=label, balanced_acc=balanced_accuracy_score(yte, p), k_artic=k))

    if test == "A":
        a = rng.randn(n_ch); a /= np.linalg.norm(a)
        waves = np.stack([smooth_wave(rng, L) for _ in range(6)])
        derange = np.roll(np.arange(6), 1 + rng.randint(5))
        Xo_c = Xo + AMP * a[None, :, None] * rng.randn(len(Xo), 1, Xo.shape[-1])  # muscle-like activity
        Xp_c = Xp.copy()
        Xp_c[tr] += AMP * a[None, :, None] * waves[y_all[tr]][:, None, :]
        Xp_c[te] += AMP * a[None, :, None] * waves[derange[y_all[te]]][:, None, :]
        ytr, yte, runtr = y_all[keep_tr], y_all[keep_te], blk[keep_tr]
        fit_eval(Xp[keep_tr], ytr, runtr, Xp[keep_te], yte, label="clean, plain")
        fit_eval(Xp_c[keep_tr], ytr, runtr, Xp_c[keep_te], yte, label="confound, plain")
        asp = ar.ArticulationSubspace(n_perm=100, seed=seed).fit(
            T.center(Xo_c[keep_tr], n_out), T.center(Xs[keep_tr], n_out))
        fit_eval(asp.transform(Xp_c[keep_tr]), ytr, runtr, asp.transform(Xp_c[keep_te]), yte,
                 label="confound, + articulation projection", k=asp.k)
    elif test == "C":
        Xa, _ = prep.transform(T.window_padded(d["X"], times, "action", T.SHIFT))
        L = min(L, Xa.shape[-1])
        Xp, Xa = T.center(Xp, L), T.center(Xa, L)
        ytr, yte, runtr = y_all[keep_tr], y_all[keep_te], blk[keep_tr]
        a = rng.randn(n_ch); a /= np.linalg.norm(a)
        waves = np.stack([smooth_wave(rng, L) for _ in range(6)])
        derange = np.roll(np.arange(6), 1 + rng.randint(5))
        fit_eval(Xp[keep_tr], ytr, runtr, Xp[keep_te], yte, label="clean, plain")

        def lda_transfer(src, tgt):
            b_src, b_tgt = folds.bin_time(T.center(src, n_out), T.SFREQ), folds.bin_time(T.center(tgt, n_out), T.SFREQ)
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(b_src.reshape(len(b_src), -1), ytr)
            return balanced_accuracy_score(yte, clf.predict(b_tgt.reshape(len(b_tgt), -1)))

        out.append(dict(condition="c2, clean", balanced_acc=lda_transfer(Xa[keep_tr], Xp[keep_te])))
        for mode in ("trial", "constant"):
            amp = rng.uniform(0, 2, len(y_all)) if mode == "trial" else np.ones(len(y_all))
            wave_tr = AMP * amp[:, None, None] * a[None, :, None] * waves[y_all][:, None, :]
            wave_te = AMP * amp[:, None, None] * a[None, :, None] * waves[derange[y_all]][:, None, :]
            Xa_c = (Xa + wave_tr).astype(np.float32)  # source window, same amplitude as the carried-over part
            Xp_c = (Xp + np.where(te[:, None, None], wave_te, wave_tr)).astype(np.float32)
            out.append(dict(condition=f"c2, {mode}", balanced_acc=lda_transfer(Xa_c[keep_tr], (Xp + wave_tr)[keep_te])))
            T.CFG["n_classes"], T.CFG["n_val_eval"] = 6, None
            enc = T.train_encoder_only(Xa_c[keep_tr], ytr, seed + 100, n_out)
            source = [T.embed(enc, Xa_c[keep_tr], n_out)]
            for lam in (0.0, 0.3, 1.0, 10.0, 100.0):
                label = f"+ penalty ({lam:g})" if lam else "plain"
                carry = source if lam else None
                run_map = {v: i for i, v in enumerate(np.unique(runtr))}
                r = np.array([run_map[v] for v in runtr])
                T.CFG["n_classes"], T.CFG["n_val_eval"] = 6, None
                net, _, _ = T.train_model(Xp_c[keep_tr], ytr, r, np.zeros(len(ytr), int), runtr == val_block, seed,
                                          n_out, 0.0, 0.0, lam, carry)
                row = dict(condition=f"{mode}, {label}", balanced_acc=balanced_accuracy_score(yte, predict(net, Xp_c[keep_te], n_out)))
                if mode == "trial":
                    with torch.no_grad():
                        ztr = T.batched(net.encoder, T.center(torch.tensor(Xp_c[keep_tr]), n_out)).numpy()
                        zte = T.batched(net.encoder, T.center(torch.tensor(Xp_c[keep_te]), n_out)).numpy()
                    reg = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(ztr, amp[keep_tr])
                    row["amp_r2"] = r2_score(amp[keep_te], reg.predict(zte))
                out.append(row)
    else:  # B: drift
        half_of_block = {v: i % 2 for i, v in enumerate(blocks_tr)}
        obj_half = (y_all >= 3).astype(int)
        sel_tr = keep_tr & np.array([half_of_block.get(v, -1) == h for v, h in zip(blk, obj_half)])
        pats = {v: rng.randn(n_ch) for v in blocks_tr}
        pats = {v: AMP * p / np.linalg.norm(p) for v, p in pats.items()}
        Xp_c = Xp.copy()
        for v in blocks_tr:
            Xp_c[blk == v] += pats[v][None, :, None]
        opp = {h: [v for v in blocks_tr if half_of_block[v] != h] for h in (0, 1)}
        for i in np.flatnonzero(te):
            Xp_c[i] += pats[opp[obj_half[i]][rng.randint(len(opp[obj_half[i]]))]][:, None]
        ytr, yte, runtr = y_all[sel_tr], y_all[keep_te], blk[sel_tr]
        fit_eval(Xp[sel_tr], ytr, runtr, Xp[keep_te], yte, label="clean, plain")
        fit_eval(Xp_c[sel_tr], ytr, runtr, Xp_c[keep_te], yte, label="confound, plain")
        fit_eval(Xp_c[sel_tr], ytr, runtr, Xp_c[keep_te], yte, 0.3, label="confound, + run adversary (0.3)")
        fit_eval(Xp_c[sel_tr], ytr, runtr, Xp_c[keep_te], yte, 1.0, label="confound, + run adversary (1.0)")
    return out


def main():
    global AMP
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("--test", choices=["A", "B", "C"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--amp", type=float, default=AMP, help="confound amplitude")
    ap.add_argument("--arch", default="eegnet")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    AMP = a.amp
    T.CFG.update(dropout=0.25, lr=1e-3, wd=1e-2, augment=False, arch=a.arch, carry_uncond=False)
    if a.arch == "megconformer":
        T.CFG.update(lr=1e-4, wd=5e-2, enc_kw=dict(layers=2, d_model=64, heads=4))
    rows = pd.read_csv(a.out).to_dict("records") if a.out.exists() else []  # resume: whole seeds only
    done = {(r["participant"], r["seed"]) for r in rows}
    for path in sorted(a.epochs.glob("sub-*.npz")):
        if a.subjects and path.stem.replace("sub-", "") not in a.subjects:
            continue
        d = folds.load(path)
        for seed in a.seeds:
            if (path.stem, seed) in done:
                continue
            torch.manual_seed(seed)
            rng = np.random.RandomState(1000 * seed + 7)
            fold_rows = []
            for b in np.unique(d["block"]):
                for r in run_fold(d, b, seed, a.test, rng):
                    fold_rows.append(dict(participant=path.stem, seed=seed, block=int(b), **r))
            fr = pd.DataFrame(fold_rows)
            summ = fr.groupby("condition").balanced_acc.mean()
            print(path.stem, f"seed={seed}", " | ".join(f"{k}: {100 * v:.1f}" for k, v in summ.items()),
                  flush=True)
            rows += fold_rows
            pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
