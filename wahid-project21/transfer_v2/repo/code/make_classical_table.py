"""Tables: AlignEEG against the classical and Riemannian decoders (docs/benchmark_plan.md, models 1).

Main text: for each condition, AlignEEG, the best classical decoder, the difference with the number of
participants in which AlignEEG was higher and the one-sided Wilcoxon p, and AlignEEG's rank among the
nine decoders. Supplementary: every classical decoder in every condition (mean over participants) and
the paired comparison with AlignEEG.

    python code/make_classical_table.py paper_jne/table_classical_main.tex paper_jne/table_classical.tex
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from bench_results import CONDITIONS, R, aligneeg

ORDER = ["LDA (100 ms bins)", "LDA (log band power)", "Linear SVM (100 ms bins)", "Logistic regression (100 ms bins)",
         "xDAWN + tangent space", "Tangent space", "Filter-bank tangent space", "MDM"]
LABEL = {"LDA (100 ms bins)": "Shrinkage LDA, 100\\,ms bins", "LDA (log band power)": "Shrinkage LDA, log band power",
         "Linear SVM (100 ms bins)": "Linear SVM, 100\\,ms bins",
         "Logistic regression (100 ms bins)": "Logistic regression, 100\\,ms bins",
         "xDAWN + tangent space": "XDAWN + tangent space", "Tangent space": "Tangent space",
         "Filter-bank tangent space": "Filter-bank tangent space", "MDM": "Minimum distance to Riemannian mean"}


def p_fmt(p):
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def condition(tag, n_total):
    d = pd.read_csv(R / "bench" / f"{tag}_classical.csv")
    d = d[d.status == "ok"]
    a = aligneeg(tag)
    rows = {}
    for m in ORDER:
        x = d[d.model == m].set_index("participant").balanced_acc * 100
        assert len(x) == n_total, (tag, m, len(x))
        diff = (a.reindex(x.index) - x).to_numpy()
        rows[m] = dict(mean=x.mean(), diff=diff.mean(), up=int((diff > 0).sum()), n=len(diff),
                       p=wilcoxon(diff, alternative="greater").pvalue)
    return rows, a


def main(out_main, out_supp):
    res = {tag: condition(tag, n) for tag, _, n, _ in CONDITIONS}
    # main-text table
    lines = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
             "Condition (chance) & AlignEEG & Best classical decoder & Difference & Higher & $p$ \\\\", "\\midrule"]
    for tag, title, n, chance in CONDITIONS:
        rows, a = res[tag]
        best = max(rows, key=lambda m: rows[m]["mean"])
        r = rows[best]
        rank = 1 + sum(rows[m]["mean"] > a.mean() for m in rows)
        lines.append(f"{title} ({chance:.1f}\\%) & {a.mean():.1f} & {LABEL[best]}, {r['mean']:.1f} & "
                     f"{r['diff']:+.1f} & {r['up']}/{r['n']} & {p_fmt(r['p'])} \\\\".replace("& -", "& $-$"))
        print(f"{title}: AlignEEG {a.mean():.1f}, rank {rank} of 9; best {best} {r['mean']:.1f}, "
              f"diff {r['diff']:+.1f}, {r['up']}/{r['n']}, p={r['p']:.4f}; "
              f"AlignEEG significantly higher than {sum(rows[m]['p'] < 0.05 for m in rows)} of 8")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(out_main, "w").write("\n".join(lines) + "\n")
    # supplementary table
    heads = " & ".join(f"{t}" for _, t, _, _ in CONDITIONS)
    lines = ["\\begin{tabular}{@{}l" + "c" * len(CONDITIONS) + "@{}}", "\\toprule", f"Decoder & {heads} \\\\", "\\midrule"]
    al = " & ".join(f"{res[tag][1].mean():.1f}" for tag, *_ in CONDITIONS)
    lines.append(f"AlignEEG & {al} \\\\")
    lines.append("\\midrule")
    for m in ORDER:
        cells = []
        for tag, *_ in CONDITIONS:
            r = res[tag][0][m]
            cells.append(f"{r['mean']:.1f} ({r['diff']:+.1f}, {r['up']}/{r['n']}, {p_fmt(r['p'])})".replace("(-", "($-$"))
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(out_supp, "w").write("\n".join(lines) + "\n")
    print("saved", out_main, out_supp)


if __name__ == "__main__":
    main(*sys.argv[1:3])
