"""v8 against the benchmark table of one task: python v8_compare.py OURS.csv BENCH.csv [BENCH.csv ...]"""
import sys

import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon

d = pd.read_csv(sys.argv[1]).set_index("participant")
B = pd.concat([pd.read_csv(f).assign(src=f) for f in sys.argv[2:]])
if "balanced_acc" not in B:
    B["balanced_acc"] = B["bacc"]
B["balanced_acc"] = B.balanced_acc.fillna(B.get("bacc"))
B["model"] = B["model"].fillna("AlignEEG") if "model" in B else "AlignEEG"
if "status" in B:
    B = B[B.status.fillna("ok") == "ok"]
t = B.pivot_table(index="participant", columns="model", values="balanced_acc").reindex(d.index)
n = t.count()
m = t.mean()
print(f"n={len(d)} chance={100 * d.chance.mean():.1f} pool={100 * d['pool'].mean():.2f} x={100 * d.x.mean():.2f} "
      f"above={(d['pool'] > d.chance).sum()} p_chance={ttest_1samp(d['pool'] - d.chance, 0, alternative='greater').pvalue:.2g}")
full = m[n == len(d)].sort_values(ascending=False)
print("complete baselines:", (100 * full.head(6)).round(2).to_dict(), "of", len(full))
print("incomplete baselines (mean on their participants, n):",
      {k: (round(100 * m[k], 1), int(n[k])) for k in m[(n < len(d)) & (n > 0)].sort_values(ascending=False).index[:6]})
for name, ref in [("x", d.x), (full.index[0], t[full.index[0]])]:
    df = d["pool"] - ref
    print(f"pool - {name}: {100 * df.mean():+.2f}, ahead {(df > 0).sum()}/{len(df)}, Wilcoxon p={wilcoxon(df).pvalue:.3g}")
