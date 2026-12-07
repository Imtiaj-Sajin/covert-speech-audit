"""Rank FROZEN_V5 against every benchmark decoder run on all participants of a task (results/bench/,
results/aligneeg_*.csv). Writes results/forward/ranking.csv and paper_forward/table_ranking.tex."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TASKS = [("meg_picture", "MEG", "Picture", 6), ("meg_action", "MEG", "Action imagery", 6),
         ("meg_silent", "MEG", "Silent naming", 6), ("meg_overt", "MEG", "Overt naming", 6),
         ("karaone_prompt", "KaraOne", "Prompt", 11), ("karaone_imagined", "KaraOne", "Imagined", 11),
         ("karaone_overt", "KaraOne", "Overt", 11), ("feis_stimulus", "FEIS", "Stimulus", 16),
         ("feis_imagined", "FEIS", "Imagined", 16), ("feis_overt", "FEIS", "Overt", 16)]
rows = []
pairs = []
for tag, ds, step, C in TASKS:
    ours = pd.read_csv(R / "forward" / f"v5_{tag}.csv").set_index("participant").bacc
    n = len(ours)
    per = {}
    for f in glob.glob(str(R / "bench" / f"{tag}*.csv")):
        d = pd.read_csv(f)
        if "status" in d:
            d = d[d["status"] == "ok"]
        for m, g in d.groupby("model"):
            per.setdefault(m, []).append(g.set_index("participant").balanced_acc)
    a = R / f"aligneeg_{tag}.csv"
    if a.exists():
        per["AlignEEG"] = [pd.read_csv(a).set_index("participant").balanced_acc]
    full = {}
    for m, parts in per.items():
        s = pd.concat(parts).groupby(level=0).mean()
        s.index = s.index.astype(str).map(lambda p: p if p.startswith("sub-") else f"sub-{p}")
        if s.index.isin(ours.index).sum() == n:
            full[m] = s.reindex(ours.index)
    means = pd.Series({m: s.mean() for m, s in full.items()}).sort_values(ascending=False)
    best = means.index[0] if len(means) else None
    rank = int((means > ours.mean()).sum()) + 1
    for pp in ours.index:
        pairs.append(dict(task=tag, participant=pp, ours=ours[pp], best_other=full[best][pp] if best else np.nan))
    p = wilcoxon(ours, full[best]).pvalue if best and (ours != full[best]).any() else np.nan
    rows.append(dict(task=tag, dataset=ds, step=step, chance=100 / C, n=n, ours=100 * ours.mean(),
                     above=int((ours > 1 / C).sum()), best_other=best, best_other_acc=100 * means.iloc[0] if best else np.nan,
                     rank=rank, of=len(means) + 1, ahead=int((ours > full[best]).sum()) if best else np.nan, p_vs_best=p))
df = pd.DataFrame(rows)
df.to_csv(R / "forward" / "ranking.csv", index=False)
pd.DataFrame(pairs).to_csv(R / "forward" / "ranking_participants.csv", index=False)
print(df.round(3).to_string(index=False))
lines = [r"\begin{tabular}{llrrrlrr}", r"\toprule",
         r"Dataset & Step & Chance & Ours & Above chance & Best other decoder & Rank & $P$ vs best \\", r"\midrule"]
for r in df.itertuples():
    lines.append(f"{r.dataset} & {r.step} & {r.chance:.1f} & {r.ours:.1f} & {r.above}/{r.n} & "
                 f"{r.best_other} ({r.best_other_acc:.1f}) & {r.rank}/{r.of} & {r.p_vs_best:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "paper_forward" / "table_ranking.tex").write_text("\n".join(lines), encoding="utf-8")
