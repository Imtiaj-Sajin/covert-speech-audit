"""Sensitivity curves: accuracy for codes planted in the imagined window, against code amplitude.

One panel per code type (own y scale), one line per dataset, amplitudes evenly spaced on the x axis
(results/sensitivity_audit_<dataset>.csv from code/sensitivity_audit.py). y: group-mean accuracy divided by chance, on a log axis,
so that datasets with different chance levels share an axis. Filled markers: detected (group-level
p < 0.05 and accuracy above the unplanted accuracy, paired Wilcoxon p < 0.05; the criterion of
Supplementary table S3); hollow: not detected. Lines are labelled directly at their right end.

    python code/make_sens_figure.py paper_jne/fig_sensitivity.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import figstyle

R = Path("results")
ALPHAS = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 1.0])
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#dedede"
# dataset colours avoid the blue and red that mean positive control and random split in other figures
DATA = [("feis", "FEIS", figstyle.RED), ("karaone", "KaraOne", figstyle.YELLOW),
        ("karaone_words", "KaraOne\nwords", figstyle.NAVY), ("chisco", "Chisco", figstyle.TEAL)]
KINDS = [("evoked", "time-locked code, $\\pm$0.1 s jitter"), ("evoked_jitter", "time-locked code, $\\pm$1 s jitter"),
         ("power", "13–30 Hz power code")]


MARKS = {"feis": "o", "karaone": "s", "karaone_words": "D", "chisco": "^"}


def main(out):
    figstyle.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    shown = [(stem, name, col, pd.read_csv(R / f"sensitivity_audit_{stem}.csv"))
             for stem, name, col in DATA if (R / f"sensitivity_audit_{stem}.csv").exists()]
    for k, (ax, (kind, title)) in enumerate(zip(axes, KINDS)):
        for stem, name, col, d in shown:
            g = d[d.kind == kind].sort_values("alpha")
            x = np.searchsorted(ALPHAS, g.alpha.to_numpy())
            rel = (g["mean"] / g.chance).to_numpy()  # accuracy as a multiple of chance (log axis)
            det = ((g.p_group < 0.05) & (g.p_vs_unplanted < 0.05)).to_numpy()
            ax.plot(x, rel, color=col, lw=1.3, zorder=2)
            ax.plot(x[det], rel[det], ls="", marker=MARKS[stem], ms=5.5, color=col, mfc=col, mew=1.3, zorder=3)
            ax.plot(x[~det], rel[~det], ls="", marker=MARKS[stem], ms=5.5, color=col, mfc="white", mew=1.3, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(0.7, 60)
        ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.axhline(1, **figstyle.CHANCE, zorder=0)
        ax.set_xlim(-0.3, len(ALPHAS) - 1 + 0.3)
        ax.set_xticks(range(len(ALPHAS)), ["0", ".1", ".2", ".3", ".5", "1"])
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlabel("amplitude ($\\times$ background)\n" + title, fontsize=8.5)
        ax.text(-0.2, 1.03, "abc"[k], transform=ax.transAxes, fontfamily="cmb10", fontsize=12, va="bottom")
    axes[0].set_ylabel("accuracy / chance (log scale)")
    h = [plt.Line2D([], [], color=col, lw=1.3, marker=MARKS[stem], ms=5.5, mfc="white", mew=1.3,
                    label=name.replace("\n", " ")) for stem, name, col, _ in shown]
    h += [plt.Line2D([], [], color=figstyle.INK, marker="o", ms=5.5, mfc=figstyle.INK, ls="", label="detected"),
          plt.Line2D([], [], color=figstyle.INK, marker="o", ms=5.5, mfc="white", mew=1.3, ls="", label="not detected")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=True, fontsize=8.5, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    figstyle.save(fig, out)
    print("saved", out, [s[1] for s in shown])


if __name__ == "__main__":
    main(sys.argv[1])
