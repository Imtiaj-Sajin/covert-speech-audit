"""Supplementary tables added in revision.

  table_specificity.tex  S13: planted non-artefactual codes run through the checks
                         (code/specificity.py): detection rate, how often each check flagged a
                         detected code, and how often the decision rule attributed it
  table_participants.tex S14: per-participant silent-naming accuracy of every decoder (code/stats.py
                         *_participants.csv), Bayes factors, and the analysis without 1006 and 1010

    python code/summarise_review.py results archive/paper_final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"

# ---------------------------------------------------------------- S13 specificity
g = pd.read_csv(R / "specificity.csv")
wide = g.pivot_table(index=["kind", "alpha", "real"], columns="condition", values="p")
accw = g.pivot_table(index=["kind", "alpha", "real"], columns="condition", values="acc")
rnd = [c for c in accw.columns if c.startswith("c4_random")]
# original C4: articulation components above chance; revised: also above every random draw
wide["c4_revised"] = np.where((wide.c4_artic_only < 0.05) & (accw.c4_artic_only > accw[rnd].max(axis=1)), 0.0, 1.0)
cols = [("c2_picture", "C2"), ("c3_gauss", "C3 noise"), ("c3_phase", "C3 phase$^{a}$"),
        ("c4_overt", "C4 overt"), ("c4_artic_only", "C4 art.$^{b}$"), ("c4_revised", "C4 art.$^{c}$")]
veto = ["c2_picture", "c3_gauss", "c4_overt", "c4_revised"]
LABEL = {"evoked": "Evoked, outside articulation subspace", "evoked_art": "Evoked, on articulation pattern",
         "induced": "Induced 13--30\\,Hz power"}
with open(OUT / "table_specificity.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}l" + "c" * (3 + len(cols)) + "@{}}\n\\toprule\n"
             "Planted code & Acc. & Detected & " + " & ".join(c for _, c in cols) + " & Attributed \\\\\n\\midrule\n")
    for kind in ["evoked", "evoked_art", "induced"]:
        w, a_ = wide.loc[kind], accw.loc[kind]
        det = w.silent < 0.05
        n = int(det.sum())
        cells = [f"{a_.silent.mean():.1f}", f"{n}/{len(det)}"]
        cells += [f"{int((w.loc[det, c] < 0.05).sum())}/{n}" for c, _ in cols]
        attr = det & (w[veto] >= 0.05).all(axis=1)
        cells.append(f"{int(attr.sum())}/{n}")
        fh.write(f"{LABEL[kind]} & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print(open(OUT / "table_specificity.tex").read())
print("random components (mean acc):", accw[rnd].mean(axis=1).groupby(level=0).mean().round(1).to_dict(),
      "articulation only:", accw.c4_artic_only.groupby(level=0).mean().round(1).to_dict())

# ---------------------------------------------------------------- S14 participants
st = pd.read_csv(R / "stats_silent.csv")
ex = pd.read_csv(R / "stats_silent_excl.csv").set_index("method")
long = pd.read_csv(R / "stats_silent_participants.csv")
acc = long.pivot(index="method", columns="participant", values="acc")
sig = long.pivot(index="method", columns="participant", values="p")
subs = list(acc.columns)
st = st[~st.method.str.startswith("Screen")]
with open(OUT / "table_participants.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}l" + "c" * len(subs) + "ccccc@{}}\n\\toprule\n"
             " & \\multicolumn{" + str(len(subs)) + "}{c}{Participant} & & \\multicolumn{3}{c}{Without 1006, 1010} \\\\\n"
             "\\cmidrule(lr){2-" + str(1 + len(subs)) + "}\\cmidrule(l){" + str(3 + len(subs)) + "-" + str(5 + len(subs)) + "}\n"
             "Decoder & " + " & ".join(s.replace("sub-", "") for s in subs) +
             " & BF$_{01}$ & Mean & $p_\\mathrm{maxT}$ & $p_\\mathrm{RE}$ \\\\\n\\midrule\n")
    for _, r in st.iterrows():
        m = r.method
        cells = [f"\\textbf{{{acc.loc[m, s]:.1f}}}" if sig.loc[m, s] < 0.05 else f"{acc.loc[m, s]:.1f}" for s in subs]
        e = ex.loc[m]
        fh.write(f"{m} & " + " & ".join(cells) +
                 f" & {r.bf01:.2f} & {e['mean']:.1f} & {fmt_p(e.p_maxT)} & {fmt_p(e.p_random)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("participants table written")
