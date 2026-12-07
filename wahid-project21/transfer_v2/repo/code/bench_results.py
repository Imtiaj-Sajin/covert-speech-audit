"""Collect the decoder benchmark (docs/benchmark_plan.md) into one table per condition.

Reads results/bench/<tag>*.csv (braindecode task and foundation models), results/bench/<tag>_classical.csv
and results/aligneeg_<tag>.csv. For each model: mean balanced accuracy over the participants it has
finished, and the paired comparison with AlignEEG on the same participants (one-sided Wilcoxon, AlignEEG
higher). Works on partial results: n gives the participants included.

    python code/bench_results.py      # prints the summary used in the text
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = Path("results")
CONDITIONS = [("meg_picture", "MEG picture", 7, 100 / 6), ("meg_overt", "MEG overt naming", 7, 100 / 6),
              ("karaone_overt", "KaraOne overt speech", 14, 100 / 11), ("karaone_prompt", "KaraOne prompt", 14, 100 / 11)]
FOUNDATION = {"Labram", "CBraMod", "EEGPT", "BIOT", "BENDR", "SignalJEPA", "EEGDINO", "CodeBrain"}


def family(model, csv_family):
    if csv_family == "classical":
        return "classical"
    return "foundation" if model in FOUNDATION else "task"


def load(tag):
    """All rows of one condition: participant, model, family, status, acc (%)."""
    fs = [f for f in glob.glob(str(R / "bench" / f"{tag}*.csv"))]
    rows = []
    for f in fs:
        d = pd.read_csv(f)
        fam = d["family"] if "family" in d else "task"
        d = d.assign(family=[family(m, x) for m, x in zip(d.model, fam)])
        rows.append(d)
    d = pd.concat(rows, ignore_index=True).drop_duplicates(["participant", "model"], keep="last")
    d["acc"] = d.get("balanced_acc", np.nan) * 100
    return d


def aligneeg(tag):
    return pd.read_csv(R / f"aligneeg_{tag}.csv").set_index("participant").balanced_acc * 100


def summary(tag):
    """One row per model: family, n, mean, AlignEEG on the same participants, difference, p, status."""
    d, a = load(tag), aligneeg(tag)
    out = []
    for (m, fam), g in d.groupby(["model", "family"]):
        ok = g[g.status == "ok"].set_index("participant").acc
        row = dict(model=m, family=fam, n=len(ok), status="ok" if len(ok) else g.status.iloc[0],
                   reason="" if len(ok) else str(g.get("reason", pd.Series([""])).iloc[0]))
        if len(ok):
            al = a.reindex(ok.index)
            diff = (al - ok).to_numpy()
            row.update(mean=ok.mean(), aligneeg=al.mean(), diff=diff.mean(),
                       p=wilcoxon(diff, alternative="greater").pvalue if len(diff) >= 5 and np.any(diff) else np.nan)
        out.append(row)
    s = pd.DataFrame(out).sort_values("mean", ascending=False, na_position="last").reset_index(drop=True)
    return s, a


def main():
    for tag, title, n_total, chance in CONDITIONS:
        s, a = summary(tag)
        ok = s[s.status == "ok"]
        complete = ok[ok.n == n_total]
        better = complete[complete["mean"] > a.mean()]
        sig = complete[complete.p < 0.05]
        print(f"\n== {title} (chance {chance:.1f}%): AlignEEG {a.mean():.1f}% over {len(a)} participants")
        print(f"   models with results: {len(ok)}; complete ({n_total} participants): {len(complete)}; "
              f"not applicable: {(s.status == 'not applicable').sum()}; time limit: {(s.status == 'time limit').sum()}")
        print(f"   complete models above AlignEEG: {len(better)} {list(better.model)}; "
              f"AlignEEG significantly higher (p<0.05) than {len(sig)} of {len(complete)}")
        print(ok.head(6)[["model", "family", "n", "mean", "aligneeg", "diff", "p"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
