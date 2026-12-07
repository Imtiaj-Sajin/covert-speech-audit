"""Supplementary table S3 of the JNE paper: detection thresholds of planted codes per dataset.

Threshold: the smallest amplitude (relative to the background activity in the code's band) at which
the group-level test gives p < 0.05 and accuracy exceeds the unplanted accuracy (paired Wilcoxon
p < 0.05); the cell gives the threshold and the accuracy reached there (results/sensitivity_audit_*.csv).
Also prints the sentence for the main text.

    python code/make_sens_table.py paper_jne/table_sens.tex
"""
import sys
from pathlib import Path

import pandas as pd

R = Path("results")
DATA = [("FEIS", "feis"), ("KaraOne", "karaone"), ("KaraOne words", "karaone_words"), ("Chisco", "chisco")]
KINDS = [("evoked", "time-locked, $\\pm$0.1\\,s"), ("evoked_jitter", "time-locked, $\\pm$1\\,s"), ("power", "band power")]


def threshold(d, kind):
    g = d[(d.kind == kind) & (d.alpha > 0)].sort_values("alpha")
    ok = g[(g.p_group < 0.05) & (g.p_vs_unplanted < 0.05)]
    if not len(ok):
        return None
    r = ok.iloc[0]
    return r.alpha, r["mean"], r.chance


def main(out):
    lines = [r"\begin{tabular}{@{}l" + "l" * len(KINDS) + "@{}}", r"\toprule",
             "Dataset (chance) & " + " & ".join(k[1] for k in KINDS) + r" \\", r"\midrule"]
    sentence = []
    for name, stem in DATA:
        f = R / f"sensitivity_audit_{stem}.csv"
        if not f.exists():
            lines.append(f"{name} & " + " & ".join("--" for _ in KINDS) + r" \\")
            continue
        d = pd.read_csv(f)
        if "p_group" not in d:  # output of the earlier version of sensitivity_audit.py
            lines.append(f"{name} & " + " & ".join("--" for _ in KINDS) + r" \\")
            continue
        chance = d.chance.iloc[0]
        cells = []
        for kind, _ in KINDS:
            th = threshold(d, kind)
            cells.append("not detected" if th is None else f"{th[0]:g} ({th[1]:.1f}\\%)")
        ch = f"{chance:.2f}" if abs(chance - 6.25) < 1e-6 else f"{chance:.1f}"  # FEIS: 1/16 = 6.25%, as in the text
        lines.append(f"{name} ({ch}\\%) & " + " & ".join(cells) + r" \\")
        th = [threshold(d, k) for k, _ in KINDS]
        sentence.append(f"{name}: " + ", ".join("--" if x is None else f"{x[0]:g}" for x in th))
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nthresholds (evoked, evoked +-1 s, power):", "; ".join(sentence))


if __name__ == "__main__":
    main(sys.argv[1])
