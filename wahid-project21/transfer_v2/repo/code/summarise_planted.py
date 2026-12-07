"""Group summaries of the two GPU analyses added in the revision, and a supplementary table.

  sensitivity of the proposed decoder (sensitivity_deep.py), next to shrinkage LDA on the same planted
  codes (sensitivity.py): mean over seeds per participant, group mean, one-sided Wilcoxon against chance
  planted carryover test (robustness.py --test C): mean over seeds and folds per participant, group mean,
  paired Wilcoxon of each penalty weight against the plain decoder, held-out R2 of the trial amplitude
  read from the embedding, and the C2 transfer that flags shared carryover

    python code/summarise_planted.py results archive/paper_final
"""
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CH = 1 / 6


def one_sided(x):
    x = np.asarray(x) - CH
    return wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0


# ---------------------------------------------------------------- sensitivity
deep = pd.concat([pd.read_csv(f) for f in sorted(glob(str(R / "sens_full_*.csv")))], ignore_index=True)
per = deep.groupby(["mode", "alpha", "participant"]).balanced_acc.mean().reset_index()
lda = {"template": pd.read_csv(R / "sensitivity.csv"), "single": pd.read_csv(R / "sensitivity_single.csv")}
rows = []
for (mode, alpha), g in per.groupby(["mode", "alpha"]):
    L = lda[mode][np.isclose(lda[mode].alpha, alpha)]
    rows.append(dict(mode=mode, alpha=alpha, n=len(g), full_model=100 * g.balanced_acc.mean(),
                     p_full=one_sided(g.balanced_acc),
                     lda=100 * L.balanced_acc.mean() if len(L) else np.nan,
                     p_lda=one_sided(L.balanced_acc) if len(L) else np.nan))
sens = pd.DataFrame(rows).sort_values(["mode", "alpha"], ascending=[False, True])  # template first
sens.to_csv(R / "summary_sensitivity_full.csv", index=False)
print(sens.round(3).to_string(index=False))

# ---------------------------------------------------------------- planted carryover
crow = []
for amp, pat in ((3.0, "robust_C_1*.csv"), (1.0, "robust_C_amp1_*.csv")):
    files = sorted(glob(str(R / pat)))
    if not files:
        continue
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    p = d.groupby(["condition", "participant"]).agg(acc=("balanced_acc", "mean"),
                                                    r2=("amp_r2", "mean")).reset_index()
    wide = p.pivot(index="participant", columns="condition", values="acc")
    for cond, g in p.groupby("condition"):
        mode = cond.split(",")[0]
        ref = f"{mode}, plain"
        paired = (wilcoxon(wide[cond], wide[ref]).pvalue
                  if "penalty" in cond and ref in wide and np.any(wide[cond] != wide[ref]) else np.nan)
        crow.append(dict(amp=amp, condition=cond, n=len(g), acc=100 * g.acc.mean(),
                         p_vs_plain=paired, amp_r2=g.r2.mean()))
carry = pd.DataFrame(crow)
if len(carry):
    carry.to_csv(R / "summary_carryover_test.csv", index=False)
    print(carry.round(3).to_string(index=False))

# ---------------------------------------------------------------- supplementary table
fmt = lambda v: "--" if pd.isna(v) else f"{v:.1f}"
fp = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
with open(OUT / "table_planted.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n"
             "Code & $\\alpha$ & Full model & $p$ & LDA & $p$ \\\\\n\\midrule\n")
    for r in sens.itertuples():
        fh.write(f"{'Template' if r.mode == 'template' else 'Single trial'} & {r.alpha:g} & {fmt(r.full_model)} & "
                 f"{fp(r.p_full)} & {fmt(r.lda)} & {fp(r.p_lda)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
if len(carry):
    order = ["clean, plain", "c2, clean", "trial, plain", "trial, + penalty (0.3)", "trial, + penalty (1)",
             "trial, + penalty (10)", "trial, + penalty (100)", "c2, trial", "constant, plain",
             "constant, + penalty (0.3)", "constant, + penalty (1)", "constant, + penalty (10)",
             "constant, + penalty (100)", "c2, constant"]
    with open(OUT / "table_carryover.tex", "w", newline="\n") as fh:
        amps = sorted(carry.amp.unique(), reverse=True)
        fh.write("\\begin{tabular}{@{}l" + "ccc" * len(amps) + "@{}}\n\\toprule\n")
        fh.write(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{Amplitude {a:g}}}" for a in amps) + " \\\\\n")
        fh.write("Condition & " + " & ".join(["\\% & $p$ & $R^2$"] * len(amps)) + " \\\\\n\\midrule\n")
        for c in order:
            cells = []
            for a in amps:
                q = carry[(carry.amp == a) & (carry.condition == c)]
                cells.append("-- & -- & --" if q.empty else
                             f"{fmt(q.acc.iloc[0])} & {fp(q.p_vs_plain.iloc[0])} & "
                             f"{'--' if pd.isna(q.amp_r2.iloc[0]) else f'{q.amp_r2.iloc[0]:.2f}'}")
            if not all(x == "-- & -- & --" for x in cells):
                fh.write(c.replace("c2, ", "C2 transfer, ") + " & " + " & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
print("tables written")
