"""Forest plot: gain of the aligned decoder over the baseline, per dataset and condition.

One row per dataset and condition: mean difference in single-trial balanced accuracy (aligned decoder
minus baseline, percentage points) with a 95% t-interval over participants, the number of participants
improved and the one-sided Wilcoxon p. AlignEEG: code/aligneeg.py (results/aligneeg_*.csv). Baseline: the reimplemented published pipeline for MEG, time-locked
shrinkage LDA for the EEG datasets (code/audit.py). Held-out blocks or sessions. Style of the MEG paper.

    python code/make_forest_figure.py paper_jne/fig_forest.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon
import figstyle

R = Path("results")
INK, MUTED, GRID, MARK, DARK = figstyle.INK, figstyle.MUTED, "#c8c8c8", figstyle.RED, figstyle.NAVY
figstyle.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def meg(step):
    d = pd.read_csv(R / "stats_upgrade_participants.csv")
    g = d[d.step == step].pivot(index="participant", columns="method", values="acc")
    a = pd.read_csv(R / f"aligneeg_meg_{step}.csv").set_index("participant").balanced_acc * 100
    return g["Base SVM (reproduced)"].reindex(a.index), a


def eeg(aligned_csv, audit_stem, analysis):
    a = pd.read_csv(R / aligned_csv).set_index("participant").balanced_acc * 100
    b = pd.read_csv(R / f"audit_{audit_stem}_participants.csv")
    b = b[b.analysis == analysis].set_index("participant").acc.reindex(a.index) * 100
    return b, a


def chisco_length():
    a = pd.read_csv(R / "aligneeg_chisco_length.csv").set_index("participant").balanced_acc * 100
    b = pd.read_csv(R / "chisco_length_participants.csv")
    b = b[(b.source == "EEG") & (b.window == "reading") & (b.features == "evoked")].set_index("participant").acc
    return b.reindex(a.index) * 100, a


def available(*files):
    return all((R / f).exists() for f in files)


# label, (baseline, aligned), kind: control or imagined. The out-of-sample controls (all but the MEG picture
# step, on which the candidate set was chosen) are added when their results exist.
CONTROLS = [
    ("MEG picture", lambda: meg("picture"), ()),
    ("MEG overt naming", lambda: meg("overt"), ()),
    ("KaraOne overt speech", lambda: eeg("aligneeg_karaone_overt.csv", "karaone_evoked", "overt"), ()),
    ("KaraOne prompt", lambda: eeg("aligneeg_karaone_prompt.csv", "karaone_evoked", "stimulus"), ()),
    ("Chisco sentence length", chisco_length, ("aligneeg_chisco_length.csv",)),
    ("FEIS overt speech", lambda: eeg("aligneeg_feis_overt.csv", "feis_evoked", "overt"), ()),
]
ROWS = [(lab, f(), "control") for lab, f, need in CONTROLS if available(*need)]
ROWS += [
    ("MEG action imagery", meg("action"), "imagined"),
    ("MEG silent naming", meg("silent"), "imagined"),
    ("KaraOne imagined speech", eeg("aligneeg_karaone_imagined.csv", "karaone_evoked", "imagined"), "imagined"),
    ("FEIS imagined speech", eeg("aligneeg_feis_imagined.csv", "feis_evoked", "imagined"), "imagined"),
]


def main(out):
    n_ctrl = sum(kind == "control" for _, _, kind in ROWS)
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(ROWS) + 1.5))
    y = len(ROWS) - 1 + 0.6
    ticks, labels = [], []
    for k, (lab, (b, a), kind) in enumerate(ROWS):
        if k == n_ctrl:
            y -= 0.6
        diff = (a.to_numpy() - b.to_numpy())
        m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
        h = tdist.ppf(0.975, len(diff) - 1) * se
        p = wilcoxon(diff, alternative="greater").pvalue
        col = MARK if kind == "control" else DARK
        ax.plot([m - h, m + h], [y, y], color=col, lw=1.4)
        ax.plot(m, y, marker="D" if kind == "control" else "s", ms=6, color=col,
                mfc=col if p < 0.05 else "white", mew=1.3, zorder=3)
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        ax.text(21.6, y, f"{m:+.1f}  [{m - h:+.1f}, {m + h:+.1f}]   {int((diff > 0).sum())}/{len(diff)}   "
                         f"{p:.3f} {stars}", va="center", fontsize=8, color=INK)
        ticks.append(y); labels.append(lab)
        y -= 1
    ax.axvline(0, **figstyle.CHANCE, zorder=0)
    ax.set_yticks(ticks, labels, fontsize=8.5)
    ax.set_xlim(-14, 21)
    ax.set_xlabel("AlignEEG minus baseline (percentage points), mean and 95% interval")
    ax.text(21.6, len(ROWS) + 0.15, "gain  [95% interval]   up   Wilcoxon p", fontsize=8, color=MUTED, va="center")
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    h = [plt.Line2D([], [], color=MARK, marker="D", ms=6, mfc="white", mew=1.3, lw=1.4, label="positive controls"),
         plt.Line2D([], [], color=DARK, marker="s", ms=6, mfc="white", mew=1.3, lw=1.4, label="imagined speech and imagery"),
         plt.Line2D([], [], color=INK, marker="o", ms=6, mfc=INK, ls="", label="$p<0.05$"),
         plt.Line2D([], [], color=INK, marker="o", ms=6, mfc="white", mew=1.3, ls="", label="$p\\geq0.05$")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.45, 1.0),
               columnspacing=1.0, handlelength=2.0)
    fig.subplots_adjust(left=0.24, right=0.66, top=0.86, bottom=0.11)
    figstyle.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
