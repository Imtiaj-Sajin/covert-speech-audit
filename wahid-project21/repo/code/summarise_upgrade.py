"""LaTeX table of the model-upgrade decoders (Supplementary Table S15) from code/stats_upgrade.py.

    python code/summarise_upgrade.py results/stats_upgrade.csv archive/paper_final/table_upgrade.tex
"""
import sys

import pandas as pd

STEPS = {"picture": "Picture", "overt": "Overt naming", "action": "Action imagery", "silent": "Silent naming"}


def p(x):
    return "--" if pd.isna(x) else ("$<$.001" if x < 0.001 else f"{x:.3f}")


def main(src, dst):
    df = pd.read_csv(src)
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r"Decoder & Mean & Range & $p<.05$ & $p_\mathrm{perm}$ & $p_\mathrm{maxT}$ & Gain & Better (Wilcoxon $p$) \\",
             r"\midrule"]
    for i, (step, label) in enumerate(STEPS.items()):
        g = df[df.step == step]
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for _, r in g.iterrows():
            gain = "--" if pd.isna(r.gain_vs_base) else f"{r.gain_vs_base:+.1f}"
            better = "--" if pd.isna(r.n_better) else f"{int(r.n_better)}/7 ({p(r.p_vs_base)})"
            name = r.method.replace("0.05-0.75 s", r"0.05--0.75\,s").replace("0.1-0.5 s", r"0.1--0.5\,s")
            lines.append(f"{name} & {r['mean']:.1f} & {r['min']:.1f}--{r['max']:.1f} & {int(r.n_sig)}/7 & "
                         f"{p(r.p_group_perm)} & {p(r.p_maxT)} & {gain} & {better} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(dst, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
