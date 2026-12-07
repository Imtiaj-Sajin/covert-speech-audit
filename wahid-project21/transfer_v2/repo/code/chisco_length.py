"""Positive control for Chisco: decoding sentence length instead of the 39 semantic categories.

The semantic label was not decodable even while the sentence was on screen, so we test a label with a
plain external correlate: the length of the sentence in characters, split into tertiles within each
participant (short / medium / long; balanced accuracy, chance 33.3%). Longer sentences take more
reading and more eye movements, so the reading window should decode length; the EOG channels alone are
decoded as well to show how much of it is ocular. The sentence of each trial is rebuilt from the run's
sentence list (textdataset/split_data_N.xlsx) exactly as code/prepare_chisco.py kept it; runs whose
kept trial count does not match are dropped. Decoder, preprocessing and permutations as code/audit.py
(leave-one-session-out, 1,000 permutations within sessions).

Sentence length is serially correlated within runs (neighbouring sentences have similar lengths), so slow
drift alone can decode it; the window before the sentence does. Each analysis is therefore also tested
against a circular-shift null: within each run the labels are rotated by a random offset, which keeps
their serial structure but breaks their alignment with the trials (p_circ).

    python code/chisco_length.py G:/ci_data/chisco_raw G:/ci_data/chisco_deriv/chisco
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

import audit

WINS = {"reading": (0.0, 5.0), "imagined": (5.0, 8.3), "rest": (-1.0, 0.0)}


def lengths(root, run):
    """Sentence length of every trial, in the order and with the selection of prepare_chisco.py."""
    textmap = json.load(open(root / "json" / "textmaps.json", encoding="utf-8"))
    out = np.full(len(run), -1)
    for r in np.unique(run):
        sent = pd.read_excel(root / "textdataset" / f"split_data_{r}.xlsx").iloc[:, 0].astype(str).str.strip()
        kept = [len(s) for s in sent if s in textmap]
        idx = np.flatnonzero(run == r)
        if len(kept) == len(idx):
            out[idx] = kept
        else:
            print(f"  run {r}: {len(idx)} trials but {len(kept)} sentences, dropped", flush=True)
    return out


def circ_null(y, run, pred, seed):
    rng = np.random.RandomState(seed + 7)
    ok = pred >= 0
    k = len(np.unique(y))
    idx = [np.flatnonzero(run == r) for r in np.unique(run)]
    Y = np.empty((audit.N_PERM, len(y)), int)
    for i in range(audit.N_PERM):
        for ix in idx:
            Y[i, ix] = np.roll(y[ix], rng.randint(1, len(ix)))
    return audit.balanced_acc(Y[:, ok], pred[ok], k)


def one(eeg_path, eog_path, root, features, seed):
    audit.FEATURES = features
    d = np.load(eeg_path)
    run, block, times = d["run"], d["block"], d["times"]
    n_char = lengths(root, run)
    keep = n_char >= 0
    y = np.asarray(pd.qcut(n_char[keep], 3, labels=False, duplicates="drop"))
    block, run = block[keep], run[keep]
    sf = 1.0 / np.median(np.diff(times))
    rows = []
    for source, path in (("EEG", eeg_path), ("EOG", eog_path)):
        X = np.load(path)["X"]
        for name, w in WINS.items():
            Xw = audit.crop(X, times, w)[keep].astype(np.float32)
            pred = audit.block_decode(Xw, Xw, y, block, sf)
            acc, null = audit.perm_null(y, block, pred, seed)
            cnull = circ_null(y, run, pred, seed)
            rows.append(dict(participant=eeg_path.stem, source=source, window=name, features=features, acc=acc,
                             null_mean=null.mean(), null=null, p=(1 + np.sum(null >= acc)) / (1 + audit.N_PERM),
                             n=int((pred >= 0).sum()), bins=str(np.bincount(y).tolist()),
                             circ_mean=cnull.mean(), cnull=cnull,
                             p_circ=(1 + np.sum(cnull >= acc)) / (1 + audit.N_PERM)))
            del Xw
        del X
    print(eeg_path.stem, features, {f"{r['source']} {r['window']}": round(100 * r["acc"], 1) for r in rows}, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    eog_dir = a.data.with_name(a.data.name + "_eog")
    files = sorted(a.data.glob("sub-*.npz"))
    tasks = [(f, eog_dir / f.name, feat, i) for feat in ("evoked", "bandpower") for i, f in enumerate(files)]
    out = Parallel(n_jobs=a.jobs)(delayed(one)(f, e, a.root, feat, i) for f, e, feat, i in tasks)
    df = pd.DataFrame([r for rs in out for r in rs])
    df.drop(columns=["null", "cnull"]).to_csv("results/chisco_length_participants.csv", index=False)
    group = []
    for (src, win, feat), g in df.groupby(["source", "window", "features"], sort=False):
        acc = g.acc.to_numpy()
        gnull = np.mean(np.stack(g.null.to_numpy()), 0)
        cnull = np.mean(np.stack(g.cnull.to_numpy()), 0)
        group.append(dict(source=src, window=win, features=feat, chance=100 / 3, mean=100 * acc.mean(),
                          min=100 * acc.min(), max=100 * acc.max(), n_sig=int((g.p < 0.05).sum()), n=len(g),
                          p_perm=(1 + np.sum(gnull >= acc.mean())) / (1 + audit.N_PERM),
                          p_wilcoxon=wilcoxon(acc - g.null_mean.to_numpy(), alternative="greater").pvalue,
                          circ_mean=100 * g.circ_mean.mean(), n_sig_circ=int((g.p_circ < 0.05).sum()),
                          p_circ=(1 + np.sum(cnull >= acc.mean())) / (1 + audit.N_PERM),
                          p_wilcoxon_circ=wilcoxon(acc - g.circ_mean.to_numpy(), alternative="greater").pvalue))
    gdf = pd.DataFrame(group)
    gdf.to_csv("results/chisco_length.csv", index=False)
    print(gdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
