"""Figure 2: AlignEEG decoder and confound-control framework, drawn after the architecture figure of
Zhao et al. 2026 (Nature Neuroscience, Fig. 5a-d): line-drawn head with a grey beam to a block of raw traces,
pale title strips, thin vertical layer bars with rotated labels joined by arrows, framed groups, grey output
box. The C and W heatmaps are the real matrices of MEG participant 1002 (framework/arch_mats/arch_mats.npz).

    python code/make_fig2_framework.py paper_jne/fig_framework_new.pdf
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, os.path.dirname(__file__))
from make_fig1b_sources import draw_head  # noqa: E402

INK, MUTED = "#1a1a1a", "#7a7a7a"
LIGHT, DARK, CHECK = "#e2d9ec", "#124f6b", "#b5582a"
STRIP, OUTBOX = "#dce8f4", "#e4e4e4"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})

W_BAR = 0.21


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK,
                                                        mutation_scale=6, shrinkA=0, shrinkB=0))


def bar(ax, x, y0, y1, text, fc, fs=6.6):
    ax.add_patch(Rectangle((x, y0), W_BAR, y1 - y0, fc=fc, ec="none"))
    ax.text(x + W_BAR / 2, (y0 + y1) / 2, text, rotation=90, ha="center", va="center", fontsize=fs,
            color="white" if fc != LIGHT else INK, linespacing=1.0)


def row(ax, x, y0, y1, items, gap=0.13):
    """items: (text, colour) or ('gap', width) entries; returns list of left x of each bar and end x."""
    yc = (y0 + y1) / 2
    xs = []
    for i, (text, fc) in enumerate(items):
        if i:
            arrow(ax, x - gap, yc, x, yc)
        bar(ax, x, y0, y1, text, fc)
        xs.append(x)
        x += W_BAR + gap
    return xs, x - gap


def strip(ax, x0, x1, y, text):
    ax.add_patch(Rectangle((x0, y), x1 - x0, 0.17, fc=STRIP, ec="none"))
    ax.text((x0 + x1) / 2, y + 0.085, text, ha="center", va="center", fontsize=7.2)


def head(ax, cx, cy, s):
    w = 2.2 * s
    draw_head(ax, cx - w / 2, cy - w / 2, w)
    ox, oy = cx + 0.12 * s, cy + 0.30 * s  # sensor arc around the cranium
    th = np.linspace(np.deg2rad(-5), np.deg2rad(185), 100)
    r = 0.95 * s
    ax.plot(ox + r * np.cos(th), oy + r * np.sin(th), color=MUTED, lw=0.6, ls=(0, (2.5, 1.6)), zorder=3)
    for a in np.linspace(np.deg2rad(2), np.deg2rad(178), 13):
        ax.plot([ox + (r - 0.02) * np.cos(a), ox + (r + 0.04) * np.cos(a)],
                [oy + (r - 0.02) * np.sin(a), oy + (r + 0.04) * np.sin(a)], color=MUTED, lw=1.0, zorder=3)


def traces(ax, x0, x1, y0, y1, rng, n=13):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec=INK, lw=0.9, zorder=4))
    t = np.linspace(x0 + 0.03, x1 - 0.03, 300)
    for k in range(n):
        h = np.hanning(9)
        y = np.convolve(rng.standard_normal(t.size), h / h.sum(), "same")
        yb = y0 + (k + 0.8) * (y1 - y0) / (n + 0.6)
        ax.plot(t, yb + 0.045 * y, color=INK, lw=0.55, zorder=5)


def main(out):
    root = os.path.join(os.path.dirname(__file__), "..")
    mats = np.load(os.path.join(root, "framework", "arch_mats", "arch_mats.npz"))
    C, Wm = mats["C"], mats["W"]
    rng = np.random.default_rng(3)

    fig = plt.figure(figsize=(7.2, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 3.15)
    ax.set_aspect("equal")
    ax.axis("off")

    # a: head -> grey beam -> raw trial
    head(ax, 0.62, 2.22, 0.45)
    ax.add_patch(Polygon([(0.80, 2.70), (1.30, 2.74), (1.30, 1.72), (0.95, 2.35)], fc="#c9c9c9", ec="none",
                         alpha=0.8, zorder=1))
    traces(ax, 1.30, 2.18, 1.72, 2.74, rng)
    ax.text(1.74, 2.80, "Trial $X$ (channels × time)", ha="center", va="bottom", fontsize=6.8)
    ax.text(0.02, 3.12, "a", fontsize=10, fontweight="bold", va="top")

    # b: AlignEEG
    ya0, ya1 = 1.78, 2.70
    yca = (ya0 + ya1) / 2
    x = 2.55
    arrow(ax, 2.18, yca, x, yca)
    xs, x = row(ax, x, ya0, ya1, [("Scale", LIGHT), ("Reject trials", LIGHT)])
    # real C and W
    x += 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    hs = 0.40
    for img, yb, lab in [(C, ya1 - hs, "$C$  (mean covariance)"), (Wm, ya0 + 0.02, "$W = C^{-1/2}$")]:
        v = np.percentile(np.abs(img), 97)  # robust colour limit; a few extreme entries saturate
        ax.imshow(img, cmap="RdBu_r", vmin=-v, vmax=v, extent=(x, x + hs, yb, yb + hs), zorder=2,
                  interpolation="nearest")
        ax.add_patch(Rectangle((x, yb), hs, hs, fc="none", ec=INK, lw=0.5, zorder=3))
    ax.text(x + hs / 2, ya1 - hs - 0.025, "$C$", ha="center", va="top", fontsize=6.8)
    ax.text(x + hs / 2, ya0 - 0.03, "$W = C^{-1/2}$", ha="center", va="top", fontsize=6.8)
    x += hs + 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    bar(ax, x, ya0, ya1, "Whiten  $\\tilde{X} = WX$", DARK)
    x += W_BAR + 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    bar(ax, x, ya0, ya1, "Bin means\n25–100 ms", LIGHT)
    x += W_BAR + 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    # 11 candidate decoders, as a numbered column inside a frame
    fx0, fw = x, 0.30
    ax.add_patch(Rectangle((fx0, ya0), fw, ya1 - ya0, fc="none", ec=INK, lw=0.7))
    sq = 0.15
    for k, (lab, yy) in enumerate([("1", ya1 - 0.07 - sq), ("2", ya1 - 0.12 - 2 * sq), ("11", ya0 + 0.07)]):
        ax.add_patch(Rectangle((fx0 + (fw - sq) / 2, yy), sq, sq, fc=DARK, ec="none"))
        ax.text(fx0 + fw / 2, yy + sq / 2, lab, ha="center", va="center", color="white", fontsize=6)
    for k in range(3):
        ax.plot(fx0 + fw / 2, ya0 + 0.07 + sq + 0.06 + k * 0.05, "o", ms=1.3, color=INK)
    ax.text(fx0 + fw + 0.04, yca, "11 linear decoders", rotation=90, ha="left", va="center", fontsize=6.6)
    x = fx0 + fw + 0.20 + 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    bar(ax, x, ya0, ya1, "Inner leave-one-\nblock-out", DARK)
    x += W_BAR + 0.13
    arrow(ax, x - 0.13, yca, x, yca)
    bar(ax, x, ya0, ya1, "Select  $m^*$", LIGHT)
    x += W_BAR + 0.22
    arrow(ax, x - 0.22, yca, x, yca)
    ox0 = x
    ax.add_patch(Rectangle((ox0, yca - 0.20), 0.62, 0.40, fc=OUTBOX, ec=INK, lw=0.8))
    ax.text(ox0 + 0.31, yca, "$\\hat{y}$", ha="center", va="center", fontsize=10)
    ax.text(ox0 + 0.31, yca + 0.26, "Class of the\nheld-out block", ha="center", va="bottom", fontsize=6.8,
            linespacing=1.05)
    strip(ax, 2.55, ox0 - 0.10, 2.82, "AlignEEG decoder (training blocks only)")
    ax.text(2.40, 3.12, "b", fontsize=10, fontweight="bold", va="top")

    # c: confound-control framework
    yb0, yb1 = 0.12, 1.12
    ycb = (yb0 + yb1) / 2
    ax.plot([1.74, 1.74], [1.72, ycb], color=INK, lw=0.7)
    arrow(ax, 1.74, ycb, 2.55, ycb)
    items = [("Permutation null\nwithin blocks", LIGHT),
             ("C1  rest or pre-cue\nat chance", CHECK), ("C2  no transfer\nfrom the cue", CHECK),
             ("C3  no decoding\nfrom EOG", CHECK), ("C4  no transfer\nfrom overt speech", CHECK),
             ("Leakage test\nrandom vs block, ICC", DARK), ("Planted signals\nsmallest $a_{\\min}$", DARK),
             ("Holm\ncorrection", LIGHT)]
    xs, xend = row(ax, 2.55, yb0, yb1, items, gap=0.16)
    # frame around C1-C4
    fx0, fx1 = xs[1] - 0.05, xs[4] + W_BAR + 0.05
    ax.add_patch(Rectangle((fx0, yb0 - 0.05), fx1 - fx0, yb1 - yb0 + 0.10, fc="none", ec=INK, lw=0.7))
    ax.text(fx1 - 0.03, yb1 + 0.07, "Checks", ha="right", va="bottom", fontsize=6.6)
    # fork to the two outcomes
    xf = xend + 0.18
    ax.plot([xend, xf], [ycb, ycb], color=INK, lw=0.7)
    ax.plot([xf, xf], [ycb - 0.28, ycb + 0.28], color=INK, lw=0.7)
    for dy, txt in [(0.28, "All pass, planted codes found:\nattributed to imagined speech"),
                    (-0.28, "Otherwise: the source\nis reported (cue, eyes,\nmuscles, leakage)")]:
        arrow(ax, xf, ycb + dy, xf + 0.16, ycb + dy)
        ax.text(xf + 0.20, ycb + dy, txt, ha="left", va="center", fontsize=6.4, linespacing=1.1)
    strip(ax, 2.55, xend, 1.36, "Confound-control framework (every result)")
    ax.text(2.40, 1.56, "c", fontsize=10, fontweight="bold", va="top")

    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=250)
    print("saved", out, "end x", round(xend, 2), round(ox0 + 0.62, 2))


if __name__ == "__main__":
    main(sys.argv[1])
