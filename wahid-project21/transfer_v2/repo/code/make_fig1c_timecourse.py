"""Figure 1c: measured MEG decoding accuracy across the trial (diagonal of the temporal-generalisation
matrices, train time = test time), 7 participants. Drawn in the style of the result plots of Zhao et al. 2026
(Nature Neuroscience): thin individual lines, group mean with s.e.m. band, dashed chance line, coloured
window bands, significance bar underneath (one-sided t-test against chance, Benjamini-Hochberg FDR).

    python code/make_fig1c_timecourse.py paper_jne/fig1c_timecourse.pdf
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

INK, MUTED = "#1a1a1a", "#7a7a7a"
WIN = [(0, 2, "Picture", "#d7301f"), (2, 4, "Action\nimagery", "#3a7dc2"), (4, 6, "Silent\nnaming", "#4b2a9e"),
       (6, 8, "Overt\nnaming", "#e8742c")]
CHANCE = 100 / 6
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})


def bh(p):
    n = p.size
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.clip(q, 0, 1)
    return out


def main(out):
    root = os.path.join(os.path.dirname(__file__), "..", "results", "checks")
    files = sorted(glob.glob(os.path.join(root, "tg_sub-*.npy")))
    t = np.load(os.path.join(root, "tg_starts.npy")) + 0.25
    acc = np.array([np.diag(np.load(f)) for f in files]) * 100  # participants x time
    n = acc.shape[0]
    m, se = acc.mean(0), acc.std(0, ddof=1) / np.sqrt(n)
    p = stats.ttest_1samp(acc, CHANCE, axis=0, alternative="greater").pvalue
    sig = bh(p) < 0.05
    print(f"{n} participants, peak {m.max():.1f}% at {t[m.argmax()]:.2f} s")

    fig = plt.figure(figsize=(3.6, 2.45))
    ax = fig.add_axes([0.14, 0.17, 0.82, 0.62])
    ymin, ymax = 5, max(55, np.ceil(acc.max() / 5) * 5)
    for a, b, name, col in WIN:
        ax.axvspan(a, b, color=col, alpha=0.07, lw=0)
        ax.text((a + b) / 2, ymax + 1.5, name, ha="center", va="bottom", color=col, fontsize=6.8,
                linespacing=1.05, clip_on=False)
    for x in range(0, 9, 2):
        ax.axvline(x, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    for row in acc:
        ax.plot(t, row, color="#b5b5b5", lw=0.5)
    ax.fill_between(t, m - se, m + se, color=INK, alpha=0.18, lw=0)
    ax.plot(t, m, color=INK, lw=1.3)
    ax.axhline(CHANCE, color=INK, lw=0.7, ls=(0, (4, 2)))
    ax.text(t[-1], CHANCE - 1.2, "chance", ha="right", va="top", fontsize=6.3, color=MUTED)

    # significance bar
    dt = t[1] - t[0]
    ys = ymin + 2.5
    i = 0
    while i < sig.size:
        if sig[i]:
            j = i
            while j + 1 < sig.size and sig[j + 1]:
                j += 1
            ax.plot([t[i] - dt / 2, t[j] + dt / 2], [ys, ys], color=INK, lw=2.2, solid_capstyle="butt")
            i = j + 1
        else:
            i += 1
    ax.text(2.45, ys, "P < 0.05 (FDR)", fontsize=6, color=MUTED, va="center")

    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(range(0, 9, 2))
    ax.set_xlabel("Time from picture onset (s)")
    ax.set_ylabel("Decoding accuracy (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h1, = ax.plot([], [], color=INK, lw=1.3)
    h2, = ax.plot([], [], color="#b5b5b5", lw=0.8)
    ax.legend([h1, h2], [f"Mean ± s.e.m. (n = {n})", "Individual participants"], loc="upper right",
              bbox_to_anchor=(1.0, 0.98), frameon=False, fontsize=6.3, handlelength=1.6)

    fig.text(0.01, 0.985, "c", fontsize=10, fontweight="bold", va="top")
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=250)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
