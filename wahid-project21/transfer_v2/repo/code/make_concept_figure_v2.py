"""Concept figure, v2 (Nature-style redesign of fig_concept).

(a) The MEG trial as a paradigm strip: what the participant saw or did in each 2-s window (screens), a
    schematic MEG trace on the same time axis, and the predicted decoding track (rises with the picture
    and with overt naming, at chance through action imagery and silent naming).
(b) Candidate sources of decodable signal and their routes to the EEG and MEG sensors.
(c) Why segment splits inflate accuracy: 1-s segments of one trial share band power (high within-trial
    ICC); a random split puts sibling segments in training and test, a held-out block keeps them apart.

All panels are schematic. Colours by meaning, the same in every panel:
  red stimulus, light blue action imagery, navy covert (imagined) speech, orange articulation / overt.

    python code/make_concept_figure_v2.py paper_jne/fig_concept_v2.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

STIM, ACT, COVERT, ART, EYE = "#d7301f", "#6baed6", "#2b4ea8", "#e8742c", "#7a7a7a"
INK, MUTED, LIGHT = "#1a1a1a", "#6b6b6b", "#bdbdbd"
TINT = {STIM: "#fbe0dc", ACT: "#e3eff8", COVERT: "#e1e6f3", ART: "#fde8d8"}

plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def plabel(fig, x, y, s):
    fig.text(x, y, s, fontsize=10, fontweight="bold", va="top", ha="left")


def arrow(ax, p, q, col, ls="-", rad=0.15, lw=1.0, ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=6, shrinkA=0, shrinkB=1))


# ---------------------------------------------------------------------------------------------------- (a)
def screen(ax, cx, y0, w, h, ls="-"):
    ax.add_patch(Rectangle((cx - w / 2, y0), w, h, fc="white", ec=INK, lw=0.9, ls=ls, zorder=3))


def bubble(ax, cx, cy, text, dashed, col):
    ax.add_patch(FancyBboxPatch((cx - 0.36, cy - 0.28), 0.72, 0.56, boxstyle="round,pad=0.05,rounding_size=0.25",
                                fc="white", ec=col, lw=0.9, ls=(0, (2.5, 1.5)) if dashed else "-", zorder=4))
    # tail
    ax.plot([cx - 0.18, cx - 0.30, cx - 0.05], [cy - 0.33, cy - 0.58, cy - 0.33], color=col, lw=0.9,
            ls=(0, (2.5, 1.5)) if dashed else "-", zorder=4)
    ax.add_patch(Rectangle((cx - 0.17, cy - 0.36), 0.14, 0.06, fc="white", ec="none", zorder=5))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7, color=MUTED if dashed else INK, zorder=6,
            style="italic" if dashed else "normal")


def cup(ax, cx, cy, col):
    ax.add_patch(Rectangle((cx - 0.20, cy - 0.22), 0.34, 0.42, fc=TINT[col], ec=col, lw=0.9, zorder=4))
    t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ax.plot(cx + 0.14 + 0.13 * np.cos(t), cy + 0.13 * np.sin(t), color=col, lw=1.1, zorder=4)
    for k in range(3):  # steam
        yy = np.linspace(cy + 0.27, cy + 0.52, 20)
        ax.plot(cx - 0.12 + 0.1 * k + 0.025 * np.sin((yy - cy) * 25), yy, color=LIGHT, lw=0.7, zorder=4)


def imagined_use(ax, cx, cy, col):
    """Action imagery: the object drawn dashed (imagined) with a curved 'lift' arrow."""
    ls = (0, (2.5, 1.5))
    ax.add_patch(Rectangle((cx - 0.24, cy - 0.20), 0.34, 0.42, fc="white", ec=col, lw=0.9, ls=ls, zorder=4))
    t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ax.plot(cx + 0.10 + 0.13 * np.cos(t), cy + 0.01 + 0.13 * np.sin(t), color=col, lw=0.9, ls=ls, zorder=4)
    arrow(ax, (cx + 0.38, cy - 0.15), (cx + 0.30, cy + 0.42), col, rad=0.5, lw=0.9, ms=6)


def meg_trace(rng):
    t = np.linspace(-0.6, 8.3, 2600)
    y = 0.06 * np.convolve(rng.standard_normal(t.size), np.ones(9) / 9, "same")
    y += 0.03 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))  # alpha
    y += 0.38 * np.exp(-((t - 0.17) / 0.05) ** 2) - 0.25 * np.exp(-((t - 0.32) / 0.07) ** 2)  # visual ERF
    for on in (2.0, 4.0):
        y += 0.10 * np.exp(-((t - on - 0.15) / 0.06) ** 2)  # small cue response
    burst = (t > 6.25) & (t < 7.2)  # overt speech: muscle burst
    env = np.zeros_like(t)
    env[burst] = np.sin(np.pi * (t[burst] - 6.25) / 0.95) ** 1.2
    y += env * 0.40 * rng.standard_normal(t.size)
    return t, y


def panel_a(ax):
    rng = np.random.default_rng(3)
    wins = [(0, 2, STIM, "Picture", "stimulus"), (2, 4, ACT, "Action imagery", "preparation"),
            (4, 6, COVERT, "Silent naming", "covert speech"), (6, 8, ART, "Overt naming", "articulation")]
    ytr, ylo = 5.2, 4.25            # trace centre, bottom of window lines
    y_s0, h_s, w_s = 7.15, 1.75, 1.42  # screens
    for a, b, col, name, kind in wins:
        cx = (a + b) / 2
        ax.text(cx, 9.75, name, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
        ax.text(cx, 9.42, kind, ha="center", va="bottom", fontsize=6, color=MUTED)
        screen(ax, cx, y_s0, w_s, h_s)
        # trapezoid connectors from the screen to its window on the trace (Nature paradigm style)
        for xs, xt in ((cx - w_s / 2, a), (cx + w_s / 2, b)):
            ax.plot([xs, xt], [y_s0, ytr + 0.75], color=LIGHT, lw=0.6, zorder=1)
        # window shading behind the trace
        ax.add_patch(Rectangle((a, ylo), b - a, 6.0 - ylo, fc=TINT[col], ec="none", zorder=0))
    cup(ax, 1, 8.0, STIM)
    imagined_use(ax, 2.95, 8.25, ACT)
    ax.text(3.0, 7.42, "imagine using it", ha="center", fontsize=5.5, color=ACT)
    bubble(ax, 5.05, 8.35, "cup", True, COVERT)
    bubble(ax, 7.05, 8.35, "cup", False, ART)
    ax.text(5.0, 7.42, "silently", ha="center", fontsize=5.5, color=COVERT)
    ax.text(7.0, 7.42, "aloud", ha="center", fontsize=5.5, color=ART)
    # trace
    t, y = meg_trace(rng)
    ax.plot(t, ytr + y, color=INK, lw=0.45, zorder=2)
    for x in range(0, 9, 2):
        ax.plot([x, x], [ylo, 6.0], color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(x, ylo - 0.12, f"{x} s" if x in (0, 8) else f"{x}", ha="center", va="top", fontsize=6, color=MUTED)
    ax.text(-0.75, ytr, "MEG", ha="right", va="center", fontsize=7, fontweight="bold")
    ax.text(-0.75, ytr - 0.38, "one sensor", ha="right", va="center", fontsize=5.5, color=MUTED)
    ax.text(7.25, ytr + 0.55, "muscle burst", ha="left", fontsize=5.5, color=ART)
    ax.text(0.55, ytr + 0.62, "visual response", ha="left", fontsize=5.5, color=STIM)

    # predicted decoding track on the same time axis
    y0, y1, ych = 0.35, 3.25, 1.05
    for a, b, col, *_ in wins:
        ax.add_patch(Rectangle((a, y0), b - a, y1 - y0, fc=TINT[col], ec="none", zorder=0, alpha=0.75))
    tt = np.linspace(-0.4, 8.2, 600)
    acc = ych + 1.45 * np.exp(-((tt - 0.42) / 0.33) ** 2) + 1.75 * np.exp(-((tt - 6.85) / 0.52) ** 2)
    acc += 0.035 * np.convolve(rng.standard_normal(tt.size), np.ones(15) / 15, "same")
    ax.fill_between(tt, ych, acc, where=acc > ych, color=STIM, alpha=0.10, lw=0, zorder=1)
    ax.plot(tt, acc, color=INK, lw=1.3, zorder=3)
    ax.plot([-0.4, 8.2], [ych, ych], color=INK, lw=0.7, ls=(0, (4, 3)), zorder=2)
    ax.text(8.25, ych, "chance", va="center", ha="left", fontsize=6, color=MUTED)
    lab = [(1, "decoded", STIM), (3, "chance", ACT), (5, "chance", COVERT), (7, "decoded", ART)]
    for cx, s, col in lab:
        ax.text(cx, y1 - 0.12, s, ha="center", va="top", fontsize=6.5, color=col, fontweight="bold")
    ax.text(5.0, ych + 0.85, "planted codes at 10–30%\nof background are found here", ha="center", va="center",
            fontsize=5.3, color=COVERT, linespacing=1.15)
    ax.text(-0.75, (y0 + y1) / 2 + 0.25, "Decoding", ha="right", va="center", fontsize=7, fontweight="bold")
    ax.text(-0.75, (y0 + y1) / 2 - 0.15, "held-out blocks", ha="right", va="center", fontsize=5.5, color=MUTED)
    ax.annotate("", (-0.55, y1 - 0.1), (-0.55, y0 + 0.1),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.6, mutation_scale=6))
    ax.set_xlim(-2.1, 9.0)
    ax.set_ylim(0.1, 10.4)
    ax.axis("off")


# ---------------------------------------------------------------------------------------------------- (b)
def panel_b(ax):
    """Illustrated head (paper_jne/assets/head_brain_rgba.png, face to the left) with the sources annotated."""
    img = plt.imread("paper_jne/assets/head_brain_rgba.png")
    H, W = img.shape[:2]
    ax.imshow(img, extent=(0, W, H, 0), zorder=1)
    t = np.linspace(np.deg2rad(198), np.deg2rad(350), 120)
    ax.plot(660 + 600 * np.cos(t), 450 + 520 * np.sin(t), color="#b5b5b5", lw=5, alpha=0.45,
            solid_capstyle="round", zorder=2)
    for x_, y_ in np.load("paper_jne/assets/electrodes.npy"):
        ax.add_patch(Circle((x_, y_), 19, fc="white", ec=INK, lw=0.7, zorder=4))
    ax.text(660, -110, "MEG helmet", ha="center", fontsize=6, color=MUTED)
    lab = dict(fontsize=6.5, va="center", linespacing=1.2)

    def tag(x, y, title, sub, col, ha="left"):
        ax.text(x, y - 32, title, color=col, fontweight="bold", ha=ha, **lab)
        ax.text(x, y + 52, sub, color=MUTED, ha=ha, fontsize=5.6, va="center", linespacing=1.15)

    tag(-700, 120, "Covert speech", "speech motor cortex\n(the target; not detected)", COVERT)
    arrow(ax, (-40, 150), (540, 345), COVERT, ls=(0, (3, 2)), rad=-0.25)
    tag(1330, 150, "Heard prompt", "auditory cortex", STIM)
    arrow(ax, (1320, 165), (770, 365), STIM, rad=0.25)
    tag(1330, 600, "Picture or text", "visual cortex", STIM)
    arrow(ax, (1320, 590), (1060, 430), STIM, rad=0.2)
    tag(-700, 520, "Eye movements", "EOG", EYE)
    arrow(ax, (-250, 525), (262, 535), EYE, rad=0.0)
    tag(-700, 860, "Articulation", "temporalis, masseter,\nlip muscles", ART)
    arrow(ax, (-60, 815), (450, 590), ART, rad=-0.25)
    arrow(ax, (-60, 860), (560, 830), ART, rad=-0.12)
    arrow(ax, (-60, 900), (185, 850), ART, rad=0.05)
    ax.set_xlim(-720, 1760)
    ax.set_ylim(1180, -200)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------------------------------- (c)
def panel_c(ax):
    trial_cols = ["#f4c64e", "#e8742c", "#a6611a"]  # three trials; sibling segments share a colour
    s, g = 0.34, 0.05            # segment size, gap
    x0 = 0.0

    def block(xb, yb, test_mask, label=None):
        for tr in range(3):
            for k in range(4):
                x = xb + (tr * 4 + k) * (s + g) + tr * 0.14
                is_test = test_mask[tr][k]
                ax.add_patch(Rectangle((x, yb), s, s, fc=trial_cols[tr], ec=INK if is_test else "white",
                                       lw=1.1 if is_test else 0.6, alpha=1.0 if is_test else 0.45, zorder=3))
                if is_test:
                    ax.text(x + s / 2, yb + s / 2, "T", ha="center", va="center", fontsize=5.5, color="white",
                            fontweight="bold", zorder=4)
        if label:
            ax.text(xb + 2.42, yb + s + 0.10, label, ha="center", fontsize=5.8, color=MUTED)

    w_blk = 12 * (s + g) + 0.28
    # header: one trial cut into 1-s segments
    ax.text(x0, 4.55, "One trial, cut into 1-s segments", fontsize=6.5, fontweight="bold")
    for k in range(4):
        ax.add_patch(Rectangle((x0 + k * (s + g), 3.95), s, s, fc=trial_cols[0], ec="white", lw=0.6, zorder=3))
    ax.text(x0 + 4 * (s + g) + 0.1, 4.12, "siblings share band power\n(high within-trial ICC)", fontsize=5.6,
            va="center", color=MUTED, linespacing=1.15)

    rows = [("Random split", 2.75, [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], [[0, 0, 1, 0], [0, 1, 0, 0],
                                                                                 [0, 0, 0, 1]],
             "inflated", "#c08a00", "test segments have\ntrained siblings"),
            ("Held-out block", 1.05, [[0] * 4] * 3, [[1] * 4] * 3, "valid", COVERT, "no sibling\nin training")]
    for name, yb, m1, m2, verdict, vcol, why in rows:
        ax.text(x0, yb + 0.80, name, fontsize=6.5, fontweight="bold")
        block(x0, yb, m1, "block 1")
        block(x0 + w_blk + 0.22, yb, m2, "block 2")
        xv = x0 + 2 * w_blk + 0.50
        ax.text(xv, yb + s / 2 + 0.12, verdict, fontsize=7, fontweight="bold", color=vcol, va="center")
        ax.text(xv, yb + s / 2 - 0.30, why, fontsize=5.4, color=MUTED, va="center", linespacing=1.1)
    # legend for T
    ax.add_patch(Rectangle((x0, 0.18), 0.22, 0.22, fc=MUTED, ec=INK, lw=1.0))
    ax.text(x0 + 0.11, 0.29, "T", ha="center", va="center", fontsize=5, color="white", fontweight="bold")
    ax.text(x0 + 0.32, 0.29, "test segment;  faded: training", fontsize=5.6, va="center", color=MUTED)
    ax.text(x0 + 6.6, 0.29, "higher ICC  →  larger inflation", fontsize=6, va="center",
            color=INK, style="italic")
    ax.set_xlim(-0.05, 13.0)
    ax.set_ylim(0.0, 4.75)
    ax.axis("off")


def main(out):
    fig = plt.figure(figsize=(7.2, 6.4))
    a = fig.add_axes([0.02, 0.475, 0.96, 0.515])
    b = fig.add_axes([0.0, 0.0, 0.47, 0.45])
    c = fig.add_axes([0.50, 0.04, 0.49, 0.37])
    panel_a(a)
    panel_b(b)
    panel_c(c)
    plabel(fig, 0.01, 0.995, "a")
    plabel(fig, 0.01, 0.455, "b")
    plabel(fig, 0.49, 0.455, "c")
    fig.text(0.04, 0.455, "Candidate sources of decodable signal", fontsize=7.5, fontweight="bold", va="top",
             ha="left")
    fig.text(0.52, 0.455, "Why segment splits inflate accuracy", fontsize=7.5, fontweight="bold", va="top")
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=170)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
