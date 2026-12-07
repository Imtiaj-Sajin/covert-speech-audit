"""Time course of decodable information across the trial, in every dataset.

Shrinkage LDA on 100 ms bin means of 0.5 s windows (step 0.25 s), leave-one-block-out (recording days for
Chisco); bad channels, robust scaling and rejection fitted on the training trials of each fold. Labels:
objects (MEG), phonemes (FEIS), prompts (KaraOne), sentence length in tertiles (Chisco; the 39 categories
were at chance throughout). Output: results/time_course.csv (dataset, participant, window centre, balanced
accuracy, chance).

    python code/time_course.py --jobs 6
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score

import folds

DATASETS = [("MEG", "derivatives/epochs"), ("FEIS", "derivatives/feis"),
            ("KaraOne", "G:/ci_data/karaone_deriv/karaone"), ("Chisco", "G:/ci_data/chisco_deriv/chisco")]
WIN, STEP = 0.5, 0.25


def participant(name, path):
    d = folds.load(path)
    if name == "Chisco":
        from searchlight import length_labels
        y = length_labels(d)
    else:
        y = d["y"] - d["y"].min()
    t, block = d["times"], d["block"]
    sf = 1.0 / np.median(np.diff(t))
    n = int(round(0.1 * sf))
    starts = np.arange(t[0], t[-1] - WIN + 1e-9, STEP)
    pred = {s: np.full(len(y), -1) for s in starts}
    for b in np.unique(block):
        tr_m = block != b
        prep = folds.FoldPrep().fit(d["X"][tr_m])
        Xs, keep = prep.transform(d["X"])
        tr, te = tr_m & keep, (block == b) & keep
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        for s in starts:
            sel = (t >= s - 1e-9) & (t < s + WIN - 1e-9)
            W = Xs[..., sel]
            k = W.shape[-1] // n
            F = W[..., :k * n].reshape(*W.shape[:2], k, n).mean(-1).reshape(len(W), -1)
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F[tr], y[tr])
            pred[s][te] = clf.predict(F[te])
        del Xs
    chance = 100 / len(np.unique(y))
    rows = []
    for s, p in pred.items():
        ok = p >= 0
        rows.append(dict(dataset=name, participant=path.stem, centre=round(s + WIN / 2, 3),
                         acc=100 * balanced_accuracy_score(y[ok], p[ok]), chance=chance))
    print(name, path.stem, "done", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    rows = []
    for name, root in DATASETS:
        jobs = 2 if name == "Chisco" else a.jobs
        out = Parallel(n_jobs=jobs)(delayed(participant)(name, p) for p in sorted(Path(root).glob("sub-*.npz")))
        rows += [r for o in out for r in o]
        pd.DataFrame(rows).to_csv("results/time_course.csv", index=False)
    print("saved results/time_course.csv")


if __name__ == "__main__":
    main()
