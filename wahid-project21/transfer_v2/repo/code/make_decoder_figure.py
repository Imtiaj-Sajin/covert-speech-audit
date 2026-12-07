"""Figure: single-trial accuracy of the published pipeline and of the aligned decoder, per participant.

Panels a-d: MEG picture naming, each step, reimplemented published pipeline (linear SVM, 200-400 ms)
against the aligned decoder (Euclidean alignment + model chosen inside the training blocks); lines
join the two values of one participant. Panel e: KaraOne overt speech, time-locked shrinkage LDA
against the aligned decoder. Held-out blocks; red dashed line: chance. Style of the MEG paper figures.

    python code/make_decoder_figure.py paper_jne/fig_decoder.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import figstyle

R = Path("results")
INK, MUTED, GRID, MARK = figstyle.INK, figstyle.MUTED, "#c8c8c8", figstyle.RED
BASE = figstyle.YELLOW
figstyle.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def panel(ax, base, new, chance, title, letter, labels=("published pipeline", "AlignEEG")):
    """Baseline (x) against AlignEEG (y), one marker per participant; above the diagonal = improved."""
    lo = min(base.min(), new.min(), chance) - 3
    hi = max(base.max(), new.max()) + 3
    ax.plot([lo, hi], [lo, hi], color=figstyle.INK, lw=0.8, zorder=1)
    ax.axhline(chance, **figstyle.CHANCE, zorder=0)
    ax.axvline(chance, **figstyle.CHANCE, zorder=0)
    up = new > base
    ax.plot(base[up], new[up], ls="", marker="s", ms=5.5, color=MARK, mfc="white", mew=1.4, zorder=3)
    ax.plot(base[~up], new[~up], ls="", marker="o", ms=5.5, color=BASE, mfc="white", mew=1.4, zorder=3)
    ax.plot(np.mean(base), np.mean(new), marker="*", ms=11, color=MARK, mec=figstyle.INK, mew=0.6, zorder=4)
    p = wilcoxon(new - base, alternative="greater").pvalue
    ax.set_title(f"{np.mean(base):.1f} $\\rightarrow$ {np.mean(new):.1f}%\n{int(up.sum())}/{len(base)} up, $p$ = {p:.3f}",
                 fontsize=8, pad=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(labels[0] + " (%)\n" + title, fontsize=8.5, labelpad=2)
    ax.text(-0.32, 1.13, letter, transform=ax.transAxes, fontfamily="cmb10", fontsize=12, va="bottom")


def main(out):
    d = pd.read_csv(R / "stats_upgrade_participants.csv")
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 3.0), sharey=False)
    steps = [("picture", "MEG picture"), ("overt", "MEG overt naming"), ("action", "MEG action imagery"), ("silent", "MEG silent naming")]
    for k, (step, title) in enumerate(steps):
        g = d[d.step == step].pivot(index="participant", columns="method", values="acc")
        a = pd.read_csv(R / f"aligneeg_meg_{step}.csv").set_index("participant").balanced_acc * 100
        panel(axes[k], g["Base SVM (reproduced)"].reindex(a.index).to_numpy(), a.to_numpy(), 100 / 6,
              title, "abcde"[k])
    ka = pd.read_csv(R / "aligneeg_karaone_overt.csv").set_index("participant").balanced_acc * 100
    kb = pd.read_csv(R / "audit_karaone_evoked_participants.csv")
    kb = kb[kb.analysis == "overt"].set_index("participant").acc.reindex(ka.index) * 100
    panel(axes[4], kb.to_numpy(), ka.to_numpy(), 100 / 11, "KaraOne overt speech", "e", ("shrinkage LDA", "AlignEEG"))
    axes[0].set_ylabel("AlignEEG (%)")
    h = [plt.Line2D([], [], ls="", marker="s", ms=5.5, color=MARK, mfc="white", mew=1.4, label="participant improved"),
         plt.Line2D([], [], ls="", marker="o", ms=5.5, color=BASE, mfc="white", mew=1.4, label="participant not improved"),
         plt.Line2D([], [], ls="", marker="*", ms=10, color=MARK, mec=figstyle.INK, mew=0.6, label="mean"),
         plt.Line2D([], [], color=figstyle.INK, lw=0.8, label="no change"),
         plt.Line2D([], [], **figstyle.CHANCE, label="chance")]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=True, fontsize=8, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
    figstyle.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
