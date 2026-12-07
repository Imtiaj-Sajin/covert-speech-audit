"""Reproduce the base-study classic pipeline (Patashov et al., 2026) and test its split dependence.

For each participant and each trial step (picture, action, silent, overt):
  features = all channels, 200-400 ms after step onset, 500 Hz, 1-40 Hz band-pass;
  classifier = standardisation + linear-kernel SVM (C=1), fitted on training trials only.
Two evaluation schemes are compared:
  random   - stratified random 80/20 splits (as in the base study), repeated;
  block    - leave-one-block-out (10 folds); no block contributes to both training and test.
Chance for the block scheme is estimated by permuting labels within the training data.

Usage:
    python code/reproduce_base.py data/zenodo_15789569/raw --out results/reproduce_base.csv
"""
import argparse
import os
from pathlib import Path

# One math-library thread per worker; parallelism comes from joblib (avoids oversubscription).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import mne
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import events as ev

mne.set_log_level("ERROR")
SFREQ = 500.0
BAND = (1.0, 40.0)  # base study: device noisy below 1 Hz and above 50 Hz
WINDOW = (0.2, 0.4)
N_RANDOM = 10
N_PERM = 100
SEED = 0
N_JOBS = 24


def noisy_channels(raw, z=5.0):
    """Flag channels whose log-variance is an outlier (label-free, as in the base study)."""
    lv = np.log(np.var(raw.get_data(picks="meg"), axis=1))
    med, mad = np.median(lv), np.median(np.abs(lv - np.median(lv))) * 1.4826
    names = np.array(mne.pick_info(raw.info, mne.pick_types(raw.info, meg=True))["ch_names"])
    return names[np.abs(lv - med) > z * mad].tolist()


def load_participant(paths):
    """Return per-step feature matrices, labels and block ids, concatenated over files."""
    feats = {s: [] for s in ev.STEPS}
    labels, blocks, block_offset = [], [], 0
    # Union of noisy channels over the participant's files, so every file keeps the same channels
    bads = sorted({ch for path in paths for ch in noisy_channels(mne.io.read_raw_fif(path))})
    for path in paths:
        raw = mne.io.read_raw_fif(path, preload=True)
        trials = ev.picture_events(raw)
        raw.info["bads"] = bads
        raw.pick("meg", exclude="bads").filter(*BAND, n_jobs=8)
        decim = int(raw.info["sfreq"] / SFREQ)
        for step, offset in ev.STEPS.items():
            samples = trials["sample"].values + int(offset * raw.info["sfreq"]) + raw.first_samp
            events = np.c_[samples, np.zeros_like(samples), trials.object_code.values]
            epochs = mne.Epochs(raw, events, tmin=WINDOW[0], tmax=WINDOW[1], baseline=None,
                                decim=decim, preload=True, reject_by_annotation=False)
            feats[step].append(epochs.get_data().reshape(len(epochs), -1))
        labels.append(trials.object_code.values)
        blocks.append(trials.block.values + block_offset)
        block_offset += trials.block.max()
    return ({s: np.concatenate(v) for s, v in feats.items()},
            np.concatenate(labels), np.concatenate(blocks), bads)


def model():
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))


def score_random(X, y, rng):
    splitter = StratifiedShuffleSplit(N_RANDOM, test_size=0.2, random_state=rng)
    fit = lambda tr, te: balanced_accuracy_score(y[te], model().fit(X[tr], y[tr]).predict(X[te]))
    return Parallel(n_jobs=N_JOBS)(delayed(fit)(tr, te) for tr, te in splitter.split(X, y))


def score_block(X, y, groups, permute=None, return_pred=False):
    pred = np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        y_tr = y[tr] if permute is None else permute.permutation(y[tr])
        pred[te] = model().fit(X[tr], y_tr).predict(X[te])
    return (balanced_accuracy_score(y, pred), pred) if return_pred else balanced_accuracy_score(y, pred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/reproduce_base.csv"))
    parser.add_argument("--perm", type=int, default=N_PERM)
    parser.add_argument("--subjects", nargs="*", help="participant folders to include (default: all)")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.parent / "preds").mkdir(exist_ok=True)

    rows = []
    for sub_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        if args.subjects and sub_dir.name not in args.subjects:
            continue
        paths = sorted(sub_dir.glob("*.fif"))
        if not paths:
            continue
        feats, y, groups, bads = load_participant(paths)
        print(f"sub-{sub_dir.name}: {len(y)} trials, {len(np.unique(groups))} blocks, bads={bads}")
        for step, X in feats.items():
            rng = np.random.RandomState(SEED)
            rand = score_random(X, y, rng)
            block, pred = score_block(X, y, groups, return_pred=True)
            np.save(args.out.parent / "preds" / f"svm_{step}_sub-{sub_dir.name}.npy", pred)
            seeds = rng.randint(0, 2**31 - 1, size=args.perm)
            null = Parallel(n_jobs=N_JOBS)(
                delayed(score_block)(X, y, groups, np.random.RandomState(s)) for s in seeds)
            null = null if len(null) else [np.nan]
            p = (1 + sum(n >= block for n in null)) / (1 + len(null))
            rows.append({"participant": sub_dir.name, "step": step, "n_trials": len(y),
                         "random_split": np.mean(rand), "random_split_sd": np.std(rand),
                         "block_split": block, "perm_chance_mean": np.mean(null),
                         "perm_chance_95": np.percentile(null, 95), "p_block": p})
            r = rows[-1]
            print(f"  {step:8s} random={r['random_split']:.3f}  block={block:.3f}  "
                  f"chance95={r['perm_chance_95']:.3f}  p={p:.3f}")
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
