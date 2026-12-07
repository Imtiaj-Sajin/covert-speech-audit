"""Filter control: silent-naming checks with the zero-phase band-pass of the main analysis, a causal
(minimum-phase) band-pass, and the zero-phase band-pass applied to each trial cropped at the overt
cue (code/prepare_cropped.py), for shrinkage LDA and the latency-tolerant decoder.

Reads the check statistics of code/stats.py --checks (one permutation set per participant) and
writes table_filter.tex (Supplementary Table S12).

    python code/summarise_filter.py results archive/paper_final
"""
import sys
from pathlib import Path

import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FILTERS = {"Zero-phase": "stats_checks.csv", "Causal": "stats_checks_causal.csv", "Cropped": "stats_checks_crop6.csv"}
ROWS = [("silent", "Silent naming"), ("c1_prestimulus", "C1 pre-picture"),
        ("c2_picture_to_silent", "C2 picture to silent"), ("c2_action_to_silent", "C2 action to silent"),
        ("c3_gaussian", "C3 Gaussian noise (one draw)"), ("c3_phase_random", "C3 phase-randomised (one draw)"),
        ("c4_overt_to_silent", "C4 overt to silent"), ("c4_articulation_only", "C4 articulation only"),
        ("c4_articulation_removed", "Articulation removed")]
tabs = {f: pd.read_csv(R / src).set_index(["decoder", "condition"]) for f, src in FILTERS.items()}


def cell(t, dec, cond):
    if (dec, cond) not in t.index:
        return "-- & --"
    r = t.loc[(dec, cond)]
    p = "$<$0.001" if r.p_group_perm < 0.001 else f"{r.p_group_perm:.3f}"
    return f"{r['mean']:.1f} & {p}"


with open(OUT / "table_filter.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}lcccccccccccc@{}}\n\\toprule\n"
             " & \\multicolumn{6}{c}{Shrinkage LDA} & \\multicolumn{6}{c}{Latency-tolerant} \\\\\n"
             "\\cmidrule(lr){2-7}\\cmidrule(l){8-13}\n & " +
             " & ".join(f"\\multicolumn{{2}}{{c}}{{{f}}}" for f in 2 * list(FILTERS)) + " \\\\\n"
             "Condition" + " & \\% & $p$" * 6 + " \\\\\n\\midrule\n")
    for cond, label in ROWS:
        cells = [cell(tabs[f], dec, cond) for dec in ("lda", "latency") for f in FILTERS]
        fh.write(f"{label} & " + " & ".join(cells) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print(open(OUT / "table_filter.tex").read())
