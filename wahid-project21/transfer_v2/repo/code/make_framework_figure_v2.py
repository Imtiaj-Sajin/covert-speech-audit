"""Framework figure, v2 (Nature-style redesign of fig_framework).

Upper band, AlignEEG: trial X (channels x time) from the training blocks -> scale / reject -> whitening by
W = C^{-1/2} (real C and W of MEG participant 1002, picture window, block 1 held out; from
framework/arch_mats/arch_mats.npz) -> bin means -> eleven candidate linear decoders -> inner
leave-one-block-out selects m* -> class of the held-out block.
Lower band, confound-control framework: permutation null within blocks, checks C1-C4 with the causal-filter
and drift controls, the leakage test (random vs held-out segments, within-trial ICC), planted-signal
sensitivity. Decision: imagined speech only if p_Holm < 0.05, the checks pass and planted codes are
detected; otherwise the source is reported.

    python code/make_framework_figure_v2.py paper_jne/fig_framework_v2.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

INK, MUTED, LIGHT = "#1a1a1a", "#6b6b6b", "#bdbdbd"
NAVY, LAV, GREEN, RED, ORANGE, YEL = "#1f4e79", "#d9d2e9", "#2e7d4f", "#d7301f", "#e8742c", "#e0a800"
COVERT = "#2b4ea8"
BG_DEC, BG_FW = "#e9f1f8", "#f6f0e6"

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "mathtext.fontset": "dejavusans",
                     "pdf.fonttype": 42})


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.12, z=0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, ls=ls))


def arr(ax, p, q, col=INK, lw=0.8, rad=0.0, ms=7, ls="-", z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def vbar(ax, x, y, w, h, fc, text, tc="white", fs=6.2):
    """Thin vertical layer bar with rotated text (Nature pipeline style)."""
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="none", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, rotation=90, ha="center", va="center", fontsize=fs, color=tc, zorder=4)


def heat(ax, M, x, y, s):
    v = np.percentile(np.abs(M), 98)
    ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, extent=(x, x + s, y, y + s), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=INK, lw=0.5, zorder=4))


def traces(ax, x, y, w, h, n, rng, cols, lw=0.6):
    t = np.linspace(0, 1, 300)
    for k in range(n):
        s = np.convolve(rng.standard_normal(t.size), np.ones(6) / 6, "same")
        s += 0.6 * np.sin(2 * np.pi * (6 + k) * t + k)
        s = s / (np.abs(s).max() + 1e-9)
        yk = y + h - (k + 0.5) * h / n
        ax.plot(x + t * w, yk + s * h / n * 0.42, color=cols[k % len(cols)], lw=lw, zorder=3)


def main(out):
    rng = np.random.default_rng(7)
    d = np.load("framework/arch_mats/arch_mats.npz")
    C, W = d["C"], d["W"]

    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 46)
    ax.axis("off")

    # ------------------------------------------------------------------ input (left)
    img = plt.imread("paper_jne/assets/head_brain_rgba.png")
    H, Wd = img.shape[:2]
    hw = 7.6
    ax.imshow(img, extent=(0.6, 0.6 + hw, 30.0, 30.0 + hw * H / Wd), zorder=2)
    ax.text(4.4, 29.0, "MEG / EEG", ha="center", fontsize=7, fontweight="bold")
    traces(ax, 0.8, 18.5, 7.2, 9.0, 7, rng, ["#4d4d4d"], lw=0.55)
    ax.text(4.4, 15.6, r"trial $X \in \mathbb{R}^{C \times T}$", ha="center", fontsize=6.5)
    ax.annotate("", (8.0, 18.0), (0.8, 18.0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6,
                                                              mutation_scale=6))
    ax.text(7.9, 18.35, "t", fontsize=6, color=MUTED, ha="right", style="italic")
    # split into two branches
    arr(ax, (8.6, 23.5), (11.0, 35.0), MUTED, rad=-0.25)
    arr(ax, (8.6, 21.5), (11.0, 11.0), MUTED, rad=0.25)

    # ------------------------------------------------------------------ AlignEEG band
    y0, y1 = 25.2, 44.6
    rbox(ax, 10.6, y0, 50.6, y1 - y0, BG_DEC, r=0.6)
    ax.text(11.4, y1 - 1.3, "AlignEEG decoder", fontsize=8, fontweight="bold", color=NAVY, va="center")
    ax.text(25.0, y1 - 1.3, "fitted on training blocks only", fontsize=6, color=MUTED, va="center")
    yb, hb = 28.2, 12.0
    vbar(ax, 11.8, yb, 1.4, hb, LAV, "Training blocks", tc=INK)
    vbar(ax, 13.9, yb, 1.4, hb, LAV, "Scale", tc=INK)
    vbar(ax, 16.0, yb, 1.4, hb, LAV, "Reject trials", tc=INK)
    arr(ax, (17.6, yb + hb / 2), (18.8, yb + hb / 2))
    # whitening with real matrices
    s = 5.4
    heat(ax, C, 19.2, 33.4, s)
    heat(ax, W, 26.0, 33.4, s)
    ax.text(19.2 + s / 2, 39.4, r"$C$", ha="center", fontsize=8, fontweight="bold")
    ax.text(26.0 + s / 2, 39.4, r"$W = C^{-1/2}$", ha="center", fontsize=7.5)
    ax.text(19.2 + s / 2, 32.5, "mean spatial\ncovariance", ha="center", va="top", fontsize=5.6, color=MUTED)
    ax.text(26.0 + s / 2, 32.5, "whitening", ha="center", va="top", fontsize=5.6, color=MUTED)
    ax.text(25.3, 36.1, "→", ha="center", va="center", fontsize=9)
    ax.text(23.0, 29.0, r"$\tilde{X} = W X$", ha="center", fontsize=7.5, color=NAVY)
    arr(ax, (31.8, yb + hb / 2), (33.0, yb + hb / 2))
    # bin means
    vbar(ax, 33.3, yb, 1.4, hb, NAVY, "Bin means 25–100 ms")
    arr(ax, (35.0, yb + hb / 2), (36.2, yb + hb / 2))
    # eleven candidate decoders (stacked bars)
    for k in range(5):
        ax.add_patch(Rectangle((36.6 + 0.45 * k, yb + 1.6 - 0.35 * k), 1.4, hb - 2.2, fc=GREEN, ec="white", lw=0.6,
                               zorder=3 + k, alpha=0.55 + 0.09 * k))
    ax.text(36.6 + 0.45 * 4 + 0.7, yb + 1.6 - 1.4 + (hb - 2.2) / 2, "11 linear decoders", rotation=90,
            ha="center", va="center", fontsize=6.2, color="white", zorder=9)
    ax.text(38.8, yb - 0.5, "LDA · SVM · logistic", ha="center", va="top", fontsize=5.6, color=MUTED)
    arr(ax, (39.8, yb + hb / 2), (41.0, yb + hb / 2))
    # inner selection
    rbox(ax, 41.1, yb + 2.0, 7.4, hb - 4.0, "white", ec=GREEN, lw=0.9, r=0.4, z=3)
    ax.text(44.6, yb + hb / 2 + 1.5, "inner leave-one-\nblock-out", ha="center", va="center", fontsize=6,
            zorder=4, linespacing=1.1)
    ax.text(44.6, yb + hb / 2 - 1.5, r"$m^{*} = \arg\max_m \mathrm{acc}$", ha="center",
            va="center", fontsize=5.4, color=GREEN, zorder=4)
    arr(ax, (48.6, yb + hb / 2), (49.5, yb + hb / 2))
    # output: class probabilities for the held-out block
    probs = [0.08, 0.12, 0.46, 0.10, 0.14, 0.10]
    for k, p in enumerate(probs):
        ax.add_patch(Rectangle((49.8 + 1.15 * k, yb + 2.2), 0.85, p * 15, fc=RED if k == 2 else "#c9c9c9",
                               ec="none", zorder=3))
    ax.plot([49.6, 56.9], [yb + 2.2, yb + 2.2], color=INK, lw=0.6)
    ax.text(53.3, yb + 1.6, "6 objects", ha="center", va="top", fontsize=5.6, color=MUTED)
    ax.text(53.3, yb + 10.8, r"$\hat{y}$" + "  held-out block", ha="center", fontsize=6.5)

    # ------------------------------------------------------------------ framework band
    f0, f1 = 1.2, 23.4
    rbox(ax, 10.6, f0, 50.6, f1 - f0, BG_FW, r=0.6)
    ax.text(11.4, f1 - 1.3, "Confound-control framework", fontsize=8, fontweight="bold", color="#8a5a00",
            va="center")
    ax.text(31.2, f1 - 1.3, "applied to every result", fontsize=6, color=MUTED, va="center")
    cw, ch, cy = 11.9, 17.0, 2.4
    xs = [11.4 + k * (cw + 0.45) for k in range(4)]
    titles = ["Permutation null", "Checks C1–C4", "Leakage test", "Sensitivity"]
    for x, ttl in zip(xs, titles):
        rbox(ax, x, cy, cw, ch, "white", ec="#d8cbb5", lw=0.6, r=0.35, z=1)
        ax.text(x + cw / 2, cy + ch - 1.2, ttl, ha="center", fontsize=7, fontweight="bold", va="center")

    # (1) permutation null: histogram + observed accuracy
    x = xs[0]
    g = np.exp(-0.5 * ((np.linspace(-3, 3, 15)) / 1.0) ** 2)
    for k, v in enumerate(g):
        ax.add_patch(Rectangle((x + 1.2 + 0.55 * k, cy + 5.0), 0.5, v * 6.5, fc="#bdbdbd", ec="none", zorder=3))
    ax.plot([x + 1.0, x + 10.9], [cy + 5.0, cy + 5.0], color=INK, lw=0.6)
    ax.plot([x + 9.9, x + 9.9], [cy + 5.0, cy + 12.3], color=RED, lw=1.1, ls=(0, (3, 2)))
    ax.text(x + 9.9, cy + 12.7, "observed", ha="center", fontsize=5.6, color=RED)
    ax.text(x + 4.9, cy + 12.0, "labels shuffled\nwithin blocks", ha="center", fontsize=5.6, color=MUTED,
            linespacing=1.1)
    ax.text(x + cw / 2, cy + 2.6, r"$p = \frac{1 + \#\{\mathrm{acc}^{(\pi)} \geq \mathrm{acc}\}}{1 + N}$",
            ha="center", fontsize=6.8)

    # (2) checks: four rows of chips
    x = xs[1]
    chips = [("C1", "rest at chance"), ("C2", "cue → imagined"), ("C3", "EOG regressed out"),
             ("C4", "overt → imagined")]
    for k, (c, lab) in enumerate(chips):
        yy = cy + 12.4 - k * 2.35
        rbox(ax, x + 0.6, yy - 0.75, 1.9, 1.5, NAVY, r=0.3, z=3)
        ax.text(x + 1.55, yy, c, ha="center", va="center", fontsize=6, color="white", fontweight="bold", zorder=4)
        ax.text(x + 2.9, yy, lab, va="center", fontsize=6, zorder=4)
    for x_, w_, lab in [(x + 0.6, 4.9, "causal filter"), (x + 5.9, 5.4, "drift control")]:
        rbox(ax, x_, cy + 0.9, w_, 1.6, "white", ec=NAVY, lw=0.6, r=0.3, z=3)
        ax.text(x_ + w_ / 2, cy + 1.7, lab, ha="center", va="center", fontsize=5.6, color=NAVY, zorder=4)

    # (3) leakage test: random vs held-out segments + ICC
    x = xs[2]
    cols = ["#f4c64e", "#e8742c", "#a6611a"]
    for r_, (lab, tm) in enumerate([("random", [1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]),
                                     ("held-out", [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])]):
        yy = cy + 11.3 - r_ * 2.9
        ax.text(x + 0.5, yy + 0.45, lab, fontsize=5.8, va="center")
        for k in range(12):
            t_ = tm[k]
            ax.add_patch(Rectangle((x + 4.0 + k * 0.62, yy), 0.52, 0.9, fc=cols[k // 4],
                                   alpha=1.0 if t_ else 0.4, ec=INK if t_ else "none", lw=0.7, zorder=3))
    ax.text(x + cw / 2, cy + 5.6, "inflation vs within-trial ICC", ha="center", fontsize=5.8, color=MUTED)
    ax.text(x + cw / 2, cy + 2.8, r"$\mathrm{ICC} = \frac{MS_B - MS_W}{MS_B + (k-1)\,MS_W}$", ha="center",
            fontsize=6.8)

    # (4) sensitivity: planted code in background
    x = xs[3]
    t = np.linspace(0, 1, 400)
    bg = 0.55 * np.convolve(rng.standard_normal(t.size), np.ones(8) / 8, "same") * 3
    code = 0.55 * np.sin(2 * np.pi * 7 * t) * np.exp(-((t - 0.5) / 0.22) ** 2)
    ax.plot(x + 0.8 + t * 10.3, cy + 11.4 + bg, color="#9e9e9e", lw=0.5, zorder=3)
    ax.plot(x + 0.8 + t * 10.3, cy + 11.4 + code * 2.2, color=RED, lw=1.0, zorder=4)
    ax.text(x + cw / 2, cy + 8.3, r"planted code, amplitude $a$", ha="center", fontsize=6, color=RED)
    # detection curve
    aa = np.linspace(0, 1, 50)
    det = 1 / (1 + np.exp(-(aa - 0.45) * 14))
    ax.plot(x + 2.0 + aa * 8.0, cy + 2.0 + det * 4.2, color=INK, lw=0.9, zorder=3)
    ax.plot([x + 2.0, x + 10.0], [cy + 2.0, cy + 2.0], color=INK, lw=0.5)
    ax.plot([x + 2.0 + 0.45 * 8.0] * 2, [cy + 2.0, cy + 6.2], color=RED, lw=0.8, ls=(0, (2, 2)))
    ax.text(x + 2.0 + 0.45 * 8.0, cy + 1.0, r"$a_{\min}$", ha="center", fontsize=6.5, color=RED)
    ax.text(x + 1.8, cy + 4.1, "detected", rotation=90, ha="right", va="center", fontsize=5.2, color=MUTED)

    # ------------------------------------------------------------------ decision (right)
    dx, dy = 66.2, 23.4
    dia = Polygon([(dx, dy + 5.2), (dx + 5.0, dy), (dx, dy - 5.2), (dx - 5.0, dy)], closed=True, fc="white",
                  ec=INK, lw=0.8, zorder=3)
    ax.add_patch(dia)
    ax.text(dx, dy + 1.2, r"$p_{\mathrm{Holm}} < 0.05$", ha="center", va="center", fontsize=6.6, zorder=4)
    ax.text(dx, dy - 1.0, "checks pass\nplanted codes\ndetected", ha="center", va="center", fontsize=5.2,
            zorder=4, linespacing=1.05, color=MUTED)
    arr(ax, (61.3, 35.0), (dx - 1.4, dy + 4.0), MUTED, rad=-0.2)
    arr(ax, (61.3, 12.0), (dx - 1.4, dy - 4.0), MUTED, rad=0.2)
    # outcomes
    rbox(ax, dx - 5.2, 36.6, 10.4, 4.0, COVERT, r=1.2, z=3)
    ax.text(dx, 38.6, "Imagined speech", ha="center", va="center", fontsize=7.2, color="white",
            fontweight="bold", zorder=4)
    arr(ax, (dx, dy + 5.2), (dx, 36.6), INK)
    ax.text(dx + 0.5, 32.4, "all yes", fontsize=5.8, color=MUTED, va="center")
    rbox(ax, dx - 5.2, 6.4, 10.4, 4.0, ORANGE, r=1.2, z=3)
    ax.text(dx, 8.4, "Source reported", ha="center", va="center", fontsize=7.2, color="white",
            fontweight="bold", zorder=4)
    arr(ax, (dx, dy - 5.2), (dx, 10.4), INK)
    ax.text(dx + 0.5, 14.4, "otherwise", fontsize=5.8, color=MUTED, va="center")
    ax.text(dx, 5.2, "leakage · articulation ·\nstimulus · drift · metric", ha="center", va="top", fontsize=5.6,
            color=ORANGE, linespacing=1.2)

    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=170)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
