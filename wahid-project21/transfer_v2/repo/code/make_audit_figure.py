"""Figure: summary across datasets as one grouped point-range plot.

For each analysis (x) and dataset (series), group-mean single-trial balanced accuracy as a multiple of
chance with 95% t-interval over participants; filled markers: fixed-effects permutation p < 0.05
(uncorrected, results/audit_*.csv), hollow otherwise. Shrinkage LDA, zero-phase filter. Reads
results/audit_<dataset>_<features>_participants.csv (code/audit.py).

    python code/make_audit_figure.py paper_jne/fig_summary.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

import figstyle

R = Path("results")
# (label, analysis, features)
COLS = [("cue or\nprompt\n(evoked)", "stimulus", "evoked"), ("overt\nspeech\n(power)", "overt", "power"),
        ("imagined\n(evoked)", "imagined", "evoked"), ("imagined\n(power)", "imagined", "power"),
        ("segments\nheld out\n(power)", "segments, block", "power"),
        ("segments\nat random\n(power)", "segments, random", "power")]
GROUPS = [(0, 1, "positive controls"), (2, 4, "imagined speech, held out"), (5, 5, "random split")]
DATASETS = [("MEG", "meg", figstyle.RED, "o"), ("FEIS", "feis", figstyle.YELLOW, "s"),
            ("KaraOne", "karaone", figstyle.NAVY, "D"), ("Chisco", "chisco", figstyle.TEAL, "^")]


def load(stem, feats):
    f = "evoked" if feats == "evoked" else "bandpower"
    p, g = R / f"audit_{stem}_{f}_participants.csv", R / f"audit_{stem}_{f}.csv"
    return pd.read_csv(p), pd.read_csv(g).set_index("analysis")


def main(out):
    figstyle.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    off = np.linspace(-0.24, 0.24, len(DATASETS))
    for (name, stem, col, mk), dx in zip(DATASETS, off):
        for i, (_, an, ft) in enumerate(COLS):
            part, grp = load(stem, ft)
            if an not in set(part.analysis):
                continue
            chance = grp.loc[an, "chance"]
            v = 100 * part[part.analysis == an].acc.to_numpy() / chance
            m, h = v.mean(), tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            sig = grp.loc[an, "p_perm"] < 0.05
            ax.errorbar(i + dx, m, yerr=h, color=col, lw=1.2, capsize=0, zorder=2)
            ax.plot(i + dx, m, marker=mk, ms=6, color=col, mfc=col if sig else "white", mew=1.3, zorder=3)
    ax.axhline(1, **figstyle.CHANCE, zorder=1)
    ax.text(len(COLS) - 0.55, 1.02, "chance", fontsize=8, ha="right", va="bottom")
    for a, b, lab in GROUPS:
        ax.axvspan(a - 0.45, b + 0.45, color="#f2f2f2", zorder=0) if lab != "imagined speech, held out" else None
        ax.text((a + b) / 2, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(COLS)), [c[0] for c in COLS], fontsize=8.5)
    ax.set_xlim(-0.55, len(COLS) - 0.45)
    ax.set_ylabel("balanced accuracy / chance")
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    h = [plt.Line2D([], [], color=c, marker=m, ms=6, mfc="white", mew=1.3, lw=1.2, label=n) for n, _, c, m in DATASETS]
    h += [plt.Line2D([], [], color=figstyle.INK, marker="o", ms=6, mfc=figstyle.INK, ls="", label="$p<0.05$"),
          plt.Line2D([], [], color=figstyle.INK, marker="o", ms=6, mfc="white", mew=1.3, ls="", label="$p\\geq0.05$")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=True, fontsize=8.5, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.1, handlelength=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    figstyle.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
