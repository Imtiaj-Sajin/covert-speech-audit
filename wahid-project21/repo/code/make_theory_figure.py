"""Figure: mechanisms behind the alignment gain (T1) and segment leakage (T2); docs/theory_plan.md.

Engineering line-plot style (pgfplots look): Computer Modern font, boxed axes with inward ticks, dotted
major and minor grid, logarithmic shrinkage axis, solid lines with large hollow markers, one bordered
legend box on top, a label under each panel.
(a) Shrinkage LDA on 100 ms bins of the whole window, with and without the alignment of AlignEEG, against
    fixed shrinkage lambda; mean balanced accuracy over participants, one panel per condition.
(b) The same for the window mean of each channel, where an unregularised discriminant is invariant to the
    alignment (fewer features than training trials).
(c) Random-split inflation of imagined-speech accuracy (points) against the within-trial ICC of the
    features, one panel per dataset; one marker per participant and feature family.

    python code/make_theory_figure.py paper_jne/fig_theory.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

INK, MUTED = "#000000", "#6b6b6b"
ALIGNED, PLAIN = "#e3302f", "#e0a800"   # red first (AlignEEG), then yellow; pair passes the dataviz validator
EVOKED, POWER = "#e3302f", "#e0a800"    # red, yellow
COND = [("meg_picture", "MEG picture"), ("meg_overt", "MEG overt naming"),
        ("karaone_overt", "KaraOne overt speech"), ("karaone_prompt", "KaraOne prompt")]
DATA = ["MEG", "FEIS", "KaraOne", "Chisco"]
LAM = ["0.001", "0.01", "0.1", "0.3", "0.6", "0.9"]
LAMV = [float(v) for v in LAM]
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9.5,
                     "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
                     "legend.edgecolor": INK, "legend.fancybox": False})


def grid(ax):
    ax.grid(which="major", color="#9e9e9e", lw=0.5, ls=(0, (1, 2)))
    ax.grid(which="minor", color="#cfcfcf", lw=0.4, ls=(0, (1, 2)))
    ax.set_axisbelow(True)


def accuracy_row(axes, a, feats, letter, annotate=False):
    for k, (ax, (c, lab)) in enumerate(zip(axes, COND)):
        for al, col, mk in (("plain", PLAIN, "o"), ("aligned", ALIGNED, "s")):  # aligned drawn on top
            m = [a[(a.condition == c) & (a.features == feats) & (a.alignment == al) & (a.shrinkage == l)].acc.mean()
                 for l in LAM]
            ax.plot(LAMV, m, color=col, lw=1.3, marker=mk, ms=5.5, mfc="white", mew=1.4)
        ax.set_xscale("log")
        ax.set_xlim(6e-4, 1.6)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        grid(ax)
        ax.set_xlabel("shrinkage $\\lambda$\n" + lab, fontsize=9.5, labelpad=2)
        if k == 0:
            ax.set_ylabel("balanced accuracy (%)")
            ax.text(-0.45, 1.02, letter, transform=ax.transAxes, fontfamily="cmb10", fontsize=12)
        if annotate and k == 0:
            y0, y1 = ax.get_ylim()
            sel = a[(a.condition == c) & (a.features == feats) & (a.shrinkage == "0.001")]
            ax.annotate("unregularised limit:\ntheory predicts no effect", xy=(1e-3, sel.acc.mean()),
                        xytext=(1.3e-3, y0 + 0.08 * (y1 - y0)), fontsize=7.5,
                        arrowprops=dict(arrowstyle="->", color=INK, lw=0.7, connectionstyle="arc3,rad=-0.3"))


def main(out):
    """Alignment figure: rows a (100 ms bins) and b (channel means)."""
    a = pd.read_csv("results/theory_t1_accuracy.csv")
    a["shrinkage"] = a["shrinkage"].astype(str)
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 5.0))
    accuracy_row(axes[0], a, "bins", "a")
    accuracy_row(axes[1], a, "mean", "b", annotate=True)
    mk = dict(mfc="white", mew=1.4, ms=5.5)
    handles = [plt.Line2D([], [], color=PLAIN, lw=1.3, marker="o", label="not aligned", **mk),
               plt.Line2D([], [], color=ALIGNED, lw=1.3, marker="s", label="aligned (AlignEEG)", **mk)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, fontsize=9,
               bbox_to_anchor=(0.53, 0.998), handlelength=2.4, columnspacing=1.2, borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.9, w_pad=0.5)
    fig.savefig(out)
    print("saved", out)


def leakage(out):
    """Leakage figure: (a-d) inflation against within-trial ICC per dataset; (e) out-of-dataset prediction."""
    t2 = pd.read_csv("results/theory_t2.csv")
    pr = pd.read_csv("results/theory_t2b_predictions.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    axs = axes.ravel()
    xmax = t2.icc.max() + 0.05
    for k, (ax, ds) in enumerate(zip(axs[:4], DATA)):
        for feat, col, mk in (("evoked", EVOKED, "D"), ("bandpower", POWER, "^")):
            s = t2[(t2.dataset == ds) & (t2.features == feat)]
            ax.plot(s.icc, s.inflation_rel, ls="", marker=mk, ms=5, mfc="white", mew=1.3, color=col)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xlim(-0.2, xmax)
        grid(ax)
        r = spearmanr(t2[t2.dataset == ds].icc, t2[t2.dataset == ds].inflation_rel).correlation
        ax.set_xlabel(f"within-trial ICC\n{ds} ($\\rho$ = {r:.2f})", fontsize=9, labelpad=2)
        if k % 3 == 0:
            ax.set_ylabel("inflation / chance")
        ax.text(-0.3, 1.02, "abcd"[k], transform=ax.transAxes, fontfamily="cmb10", fontsize=12)
    ax = axs[4]
    for ds, mk in zip(DATA, ("o", "s", "D", "^")):
        s = pr[pr.dataset == ds]
        ax.plot(s.predicted, s.observed, ls="", marker=mk, ms=5, mfc="white", mew=1.2, color=MUTED, label=ds)
    lim = (min(pr.predicted.min(), pr.observed.min()) - 0.1, max(pr.predicted.max(), pr.observed.max()) + 0.1)
    ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    grid(ax)
    r = spearmanr(pr.predicted, pr.observed).correlation
    ax.set_xlabel(f"predicted from the other datasets\nheld-out dataset ($\\rho$ = {r:.2f})", fontsize=9, labelpad=2)
    ax.set_ylabel("observed inflation / chance")
    ax.text(-0.3, 1.02, "e", transform=ax.transAxes, fontfamily="cmb10", fontsize=12)
    axs[5].axis("off")
    axs[5].legend(*ax.get_legend_handles_labels(), loc="center left", fontsize=8.5, frameon=True, title="panel e: held-out dataset", title_fontsize=8.5)
    mk = dict(mfc="white", mew=1.3, ms=5)
    handles = [plt.Line2D([], [], color=EVOKED, ls="", marker="D", label="time-locked features", **mk),
               plt.Line2D([], [], color=POWER, ls="", marker="^", label="band power", **mk)]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, fontsize=9,
               bbox_to_anchor=(0.53, 0.998), handlelength=2.0, columnspacing=1.2, borderpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.9, w_pad=0.6)
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
    if len(sys.argv) > 2:
        leakage(sys.argv[2])
