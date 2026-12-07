"""Supplementary table S2 of the JNE paper: every analysis of the protocol, per dataset.

Cells: group-mean balanced accuracy (%), participants above chance and fixed-effects permutation p,
from results/audit_<dataset>_<features>_participants.csv / audit_<...>.csv (zero-phase filter).

    python code/make_audit_table.py paper_jne/table_summary.tex
"""
import sys
from pathlib import Path

import pandas as pd

R = Path("results")
DATA = [("MEG", "meg"), ("FEIS", "feis"), ("KaraOne", "karaone"), ("Chisco", "chisco")]
ROWS = [("Cue or prompt, evoked", "stimulus", "evoked"), ("Overt speech, power", "overt", "bandpower"),
        ("Imagined, evoked", "imagined", "evoked"), ("Imagined, power", "imagined", "bandpower"),
        ("Held-out segments, evoked", "segments, block", "evoked"),
        ("Random segments, evoked", "segments, random", "evoked"),
        ("Held-out segments, power", "segments, block", "bandpower"),
        ("Random segments, power", "segments, random", "bandpower"),
        ("C1 rest / pre-cue, power", "rest", "bandpower"),
        (r"C2 cue $\rightarrow$ imagined, evoked", "C2 stimulus->imagined", "evoked"),
        (r"C4 overt $\rightarrow$ imagined, power", "C4 overt->imagined", "bandpower")]


def cell(stem, analysis):
    f = R / f"audit_{stem}.csv"
    if not f.exists():
        return "--"
    d = pd.read_csv(f)
    r = d[d.analysis == analysis]
    if not len(r):
        return "--"
    r = r.iloc[0]
    p = "$<$.001" if r.p_perm < 0.001 else f"{r.p_perm:.3f}".lstrip("0")
    return f"{r['mean']:.1f} ({int(r.n_sig)}/{int(r.n)}, {p})"


def main(out):
    chance = {name: pd.read_csv(R / f"audit_{stem}_evoked.csv").chance.iloc[0] for name, stem in DATA}
    lines = [r"\begin{tabular}{@{}l" + "l" * len(DATA) + "@{}}", r"\toprule",
             "Analysis & " + " & ".join(f"{n} ({6.25 if abs(chance[n] - 6.25) < 1e-6 else round(chance[n], 1):g})" for n, _ in DATA) + r" \\", r"\midrule"]
    for label, analysis, feat in ROWS:
        lines.append(label + " & " + " & ".join(cell(f"{stem}_{feat}", analysis) for _, stem in DATA) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
