"""Single-electrode decoding maps: which sensors carry the decodable information in each window.

For every participant and every channel, that channel alone is decoded with shrinkage LDA, from the
feature family of the main analysis of that window: 100 ms bin means (evoked) or log power in the five
bands of code/audit.py (power), leave-one-block-out (standardisation fitted on the
training blocks), balanced accuracy. Windows: a positive control with an external correlate (cue,
picture or overt speech; for Chisco, sentence length during reading) and the imagined-speech window of each dataset. Group level: one-sided Wilcoxon
of accuracy minus chance across participants per channel, Benjamini-Hochberg FDR over channels.
Output: results/searchlight_<dataset>.csv (participant x channel x window accuracies) and
results/searchlight_<dataset>_group.csv.

    python code/searchlight.py --jobs 6
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from statsmodels.stats.multitest import multipletests

from audit import BANDS, crop
from stats import balanced_acc

K = Path("G:/ci_data/karaone_deriv/karaone")
DATASETS = {  # folder, windows: name -> (start, end, features); positive controls first, then imagined
    "meg": (Path("derivatives/epochs"), {"picture": (0, 2, "evoked"), "overt": (6, 8, "evoked"),
                                         "imagined": (4, 6, "evoked"), "imagined_power": (4, 6, "power")}),
    "nieto": (Path("derivatives/nieto"), {"cue": (0, 1.5, "evoked"), "imagined": (1.5, 3.5, "evoked"),
                                          "imagined_power": (1.5, 3.5, "power")}),
    "feis": (Path("derivatives/feis"), {"overt": (5, 10, "power"), "imagined": (0, 5, "evoked"),
                                        "imagined_power": (0, 5, "power")}),
    "karaone": (K, {"prompt": (-2, 0, "evoked"), "overt": (5.05, 7.05, "evoked"), "imagined": (0, 5, "evoked"),
                    "imagined_power": (0, 5, "power")}),
    # Chisco: the positive control is sentence length during reading (tertiles, code/chisco_length.py)
    "chisco": (Path("G:/ci_data/chisco_deriv/chisco"), {"reading_length": (0, 5, "evoked", "length"),
                                                        "imagined": (5, 8.3, "evoked"),
                                                        "imagined_power": (5, 8.3, "power")}),
}
CHISCO_RAW = Path("G:/ci_data/chisco_raw")


def length_labels(d):
    import pandas as pd
    from chisco_length import lengths
    n = lengths(CHISCO_RAW, d["run"])
    assert (n >= 0).all()
    return np.asarray(pd.qcut(n, 3, labels=False, duplicates="drop"))


def power(X, sf):
    f, P = welch(X, sf, nperseg=min(int(sf), X.shape[-1]), axis=-1)
    return np.log(np.stack([P[..., (f >= a) & (f < b)].mean(-1) for a, b in BANDS], -1) + 1e-30)  # tr x ch x 5


def evoked(X, sf):
    n = int(round(0.1 * sf))
    k = X.shape[-1] // n
    return X[..., :k * n].reshape(*X.shape[:2], k, n).mean(-1)  # tr x ch x bins


def one(dataset, path, wins):
    d = np.load(path)
    y, block, times = d["y"] - d["y"].min(), d["block"], d["times"]
    sf = 1.0 / np.median(np.diff(times))
    X = d["X"].astype(np.float32 if dataset == "chisco" else np.float64)  # Chisco: about 6,000 trials
    X /= X.std()  # one label-free constant per participant: MEG files are in units near 1e-23
    rows = []
    y_cat = y
    for name, (t0, t1, feat, *label) in wins.items():
        y = length_labels(d) if label == ["length"] else y_cat
        k = len(np.unique(y))
        W = crop(X, times, (t0, t1))
        F = power(W, sf) if feat == "power" else evoked(W, sf)
        for c in range(F.shape[1]):
            pred = np.full(len(y), -1)
            for b in np.unique(block):
                te = block == b
                mu, sd = F[~te, c].mean(0), F[~te, c].std(0) + 1e-12
                pred[te] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                    (F[~te, c] - mu) / sd, y[~te]).predict((F[te, c] - mu) / sd)
            ok = pred >= 0
            rows.append(dict(dataset=dataset, participant=path.stem, window=name, channel=c,
                             acc=balanced_acc(y[ok][None], pred[ok], k)[0], chance=1 / k))
    print(dataset, path.stem, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for ds, (folder, wins) in DATASETS.items():
        if a.only and ds not in a.only:
            continue
        files = sorted(folder.glob("sub-*.npz"))
        out = Parallel(n_jobs=a.jobs)(delayed(one)(ds, f, wins) for f in files)
        df = pd.DataFrame([r for rs in out for r in rs])
        df.to_csv(f"results/searchlight_{ds}.csv", index=False)
        g = []
        for (w, c), s in df.groupby(["window", "channel"]):
            diff = s.acc - s.chance
            p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
            g.append(dict(window=w, channel=c, mean=100 * s.acc.mean(), chance=100 * s.chance.iloc[0], p=p))
        g = pd.DataFrame(g)
        g["p_fdr"] = g.groupby("window").p.transform(lambda p: multipletests(p, method="fdr_bh")[1])
        g.to_csv(f"results/searchlight_{ds}_group.csv", index=False)
        print(g.groupby("window").agg(best=("mean", "max"), n_fdr=("p_fdr", lambda p: int((p < 0.05).sum()))))


if __name__ == "__main__":
    main()
