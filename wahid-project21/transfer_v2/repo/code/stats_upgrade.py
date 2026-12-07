"""Statistics for the model-upgrade decoders, on every step, from saved per-trial predictions.

Uses the permutations of code/stats.py (the same 10,000 restricted within-block permutations per
participant), so p-values are aligned with those of the main analysis. For each step the decoders
form one family, corrected by single-step max-T; each is compared with the reproduced base SVM by a
paired Wilcoxon test over participants and by the number of participants it improves.

    python code/stats_upgrade.py derivatives/epochs results --out results/stats_upgrade.csv
"""
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import stats

STEPS = ["picture", "overt", "action", "silent"]
# display name -> pattern ({step}, {sub}); EEGNet variants were run on the picture step only
METHODS = {
    "Base SVM (reproduced)": "preds/svm_{step}_{sub}.npy",
    "SVM, robust scaling": "preds/joint_linear_{step}_0.20-0.40_single_{sub}.npy",
    "SVM + alignment": "preds/joint_linear_{step}_0.20-0.40_aligned_{sub}.npy",
    "SVM + alignment, pooled": "preds/joint_linear_{step}_0.20-0.40_joint_{sub}.npy",
    "Aligned, nested selection": "preds/aligneeg_meg_{step}_{sub}.npy",  # current AlignEEG (code/aligneeg.py)
    "EEGNet, single participant": "pooled_{step}_scratch_{sub}_seed*_pred.npy",
    "EEGNet, joint": "pooled_{step}_joint_{sub}_seed*_pred.npy",
    "EEGNet, joint, 0.05-0.75 s": "pooled_{step}_joint_early_{sub}_seed*_pred.npy",
    "EEGNet, joint, 0.1-0.5 s": "pooled_{step}_joint_narrow_{sub}_seed*_pred.npy",
}
REFERENCE = "Base SVM (reproduced)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/stats_upgrade.csv"))
    a = ap.parse_args()
    P = stats.Participants(a.epochs)
    rows, long = [], []
    for step in STEPS:
        found, gnulls, per_sub = [], [], {}
        for name, pat in METHODS.items():
            files = {s: sorted(glob(str(a.results / pat.format(step=step, sub=s)))) for s in P.data}
            res = P.test(files)
            if res is None:
                continue
            row, accs, gnull = stats.summarise(name, res)
            row["step"] = step
            found.append(row); gnulls.append(gnull); per_sub[name] = res
        for row, p in zip(found, stats.max_t(found, gnulls)):
            row["p_maxT"] = p
        ref = np.array([per_sub[REFERENCE][s]["acc"] for s in P.data]) if REFERENCE in per_sub else None
        for row in found:
            acc = np.array([per_sub[row["method"]][s]["acc"] for s in P.data])
            if ref is not None and row["method"] != REFERENCE:
                row["gain_vs_base"] = 100 * (acc - ref).mean()
                row["n_better"] = int((acc > ref).sum())
                row["p_vs_base"] = wilcoxon(acc, ref, alternative="greater").pvalue
            long += [dict(step=step, method=row["method"], participant=s, acc=100 * per_sub[row["method"]][s]["acc"],
                          p=per_sub[row["method"]][s]["p"]) for s in P.data]
            print(f"{step:8s} {row['method']:30s} {row['mean']:5.1f}  p_perm {row['p_group_perm']:.4f}  "
                  f"maxT {row['p_maxT']:.4f}  sig {row['n_sig']}/7", flush=True)
        rows += found
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pd.DataFrame(long).to_csv(a.out.with_name(a.out.stem + "_participants.csv"), index=False)
    cols = ["step", "method", "mean", "min", "max", "n_sig", "p_group_perm", "p_random", "p_maxT",
            "gain_vs_base", "n_better", "p_vs_base"]
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
