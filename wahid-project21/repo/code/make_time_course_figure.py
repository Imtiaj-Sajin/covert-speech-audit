"""Figure: decodable information across the trial in every dataset (results/time_course.csv).

One panel per dataset: group-mean balanced accuracy as a multiple of chance in 0.5 s windows (step 0.25 s),
with a 95% t-interval over participants; trial phases shaded as in the protocol figure; the bar under the
curve marks windows above chance (one-sided Wilcoxon over participants, Benjamini-Hochberg FDR < 0.05
within the dataset).

    python code/make_time_course_figure.py paper_jne/fig_time_course.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon

import figstyle

SHADE = {"rest": "#e6e6e6", "cue": "#f7c5c4", "imag": "#3b3b3b", "overt": "#f6e3a6", "other": "#d6ddf0"}
PHASES = {
    "MEG": ("time from picture onset (s)", "objects, 6 classes",
            [(0, 2, "cue", "picture"), (2, 4, "other", "action"), (4, 6, "imag", "silent"), (6, 8, "overt", "overt")]),
    "FEIS": ("time from imagined-speech onset (s)", "phonemes, 16 classes",
             [(-6, -1, "cue", "heard"), (-1, 0, "other", ""), (0, 5, "imag", "imagined"), (5, 10, "overt", "spoken"),
              (10, 15, "rest", "rest")]),
    "KaraOne": ("time from imagined-speech onset (s)", "prompts, 11 classes",
                [(-7, -2, "rest", "rest"), (-2, 0, "cue", "prompt"), (0, 5, "imag", "imagined"), (5, 7.5, "overt", "spoken")]),
    "Chisco": ("time from sentence onset (s)", "sentence length, 3 classes",
               [(0, 5, "cue", "reading"), (5, 8.3, "imag", "imagined")]),
}


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def main(out):
    figstyle.update({"font.size": 9})
    d = pd.read_csv("results/time_course.csv")
    names = [n for n in PHASES if n in set(d.dataset)]
    fig, axes = plt.subplots(len(names), 1, figsize=(7.2, 1.85 * len(names) + 0.4))
    axes = np.atleast_1d(axes)
    for k, (ax, name) in enumerate(zip(axes, names)):
        g = d[d.dataset == name]
        w = g.pivot_table(index="participant", columns="centre", values="acc")
        ch = g.chance.iloc[0]
        r = w.to_numpy() / ch
        m = r.mean(0)
        h = tdist.ppf(0.975, len(r) - 1) * r.std(0, ddof=1) / np.sqrt(len(r))
        x = w.columns.to_numpy(float)
        xlabel, labs, phases = PHASES[name]
        top = max(m + h) * 1.08
        for a, b, kind, lab in phases:
            ax.axvspan(a, b, color=SHADE[kind], alpha=0.55 if kind != "imag" else 0.22, lw=0, zorder=0)
            if lab:
                ax.text((a + b) / 2, 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
        ax.fill_between(x, m - h, m + h, color=figstyle.RED, alpha=0.18, lw=0, zorder=2)
        ax.plot(x, m, color=figstyle.RED, lw=1.4, marker="o", ms=3.2, mfc="white", mew=1.0, zorder=3)
        ax.axhline(1, **figstyle.CHANCE, zorder=1)
        p = [wilcoxon(r[:, i] - 1, alternative="greater").pvalue if np.any(r[:, i] != 1) else 1.0 for i in range(r.shape[1])]
        sig = bh(p) < 0.05
        lo = min(m - h) - 0.06 * (top - min(m - h))
        ax.plot(x[sig], np.full(sig.sum(), lo), ls="", marker="s", ms=3.2, color=figstyle.INK, zorder=3)
        ax.set_ylim(lo - 0.05 * (top - lo), top)
        ax.set_xlim(x.min() - 0.3, x.max() + 0.3)
        ax.set_xlabel(xlabel, fontsize=8.5, labelpad=1)
        ax.set_ylabel("acc. / chance")
        ax.text(1.005, 0.5, f"{name}\n({len(r)} participants)\n{labs}", transform=ax.transAxes, ha="left",
                va="center", fontsize=7.5)
        ax.text(-0.085, 1.0, "abcd"[k], transform=ax.transAxes, fontfamily="cmb10", fontsize=12, va="top")
    h = [plt.Line2D([], [], color=figstyle.RED, lw=1.4, marker="o", ms=3.2, mfc="white", mew=1.0,
                    label="mean with 95% interval"),
         plt.Line2D([], [], ls="", marker="s", ms=3.2, color=figstyle.INK, label="above chance (FDR $<$ 0.05)"),
         plt.Line2D([], [], **figstyle.CHANCE, label="chance")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=True, fontsize=8.5, bbox_to_anchor=(0.47, 1.0))
    fig.tight_layout(rect=(0, 0, 0.88, 0.96), h_pad=0.6)
    figstyle.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
