"""Figure 1a: MEG delayed picture-naming paradigm, drawn after the paradigm panels of Zhao et al. 2026
(Nature Neuroscience, Fig. 1a,b): trace at the bottom, dashed lines at the window edges, slanted zoom lines
up to vertical frames, one screen per window with its cue, coloured headings. Screen texts and the trace
(one MEG sensor) are illustrative, not recorded data.

    python code/make_fig1a_paradigm.py paper_jne/fig1a_paradigm.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, MUTED, FRAME = "#1a1a1a", "#666666", "#9a9a9a"
STIM, ACT, COVERT, ART = "#d7301f", "#3a7dc2", "#4b2a9e", "#e8742c"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})

WIN = [(0, 2, "Picture", STIM), (2, 4, "Action imagery", ACT), (4, 6, "Silent naming", COVERT),
       (6, 8, "Overt naming", ART)]
X = [-0.75, 1.6, 4.0, 6.4, 8.75]  # frame boundaries of the zoomed region
# vertical layout (equal aspect: 10 x-units = 7.2 in, so 3.4 y-units = 2.45 in)
Y_TR, Y_EDGE, Y_ZOOM, Y_TOP = 0.0, 0.36, 0.80, 2.80
CY, SIZE = 1.70, 0.78


def trace(rng):
    t = np.linspace(-0.5, 8.4, 4000)
    y = np.convolve(rng.standard_normal(t.size), np.ones(5) / 5, "same") * 0.05
    y += 0.025 * np.sin(2 * np.pi * 10 * t)
    y += 0.42 * np.exp(-((t - 0.13) / 0.035) ** 2) - 0.30 * np.exp(-((t - 0.24) / 0.05) ** 2)
    y += 0.12 * np.exp(-((t - 2.15) / 0.05) ** 2) + 0.10 * np.exp(-((t - 4.15) / 0.05) ** 2)
    env = np.clip(np.sin(np.pi * (t - 6.35) / 0.9), 0, None) * ((t > 6.35) & (t < 7.25))
    y += env ** 1.3 * 0.55 * rng.standard_normal(t.size)
    return t, 0.5 * y


def cup(ax, cx, cy, s=1.0, col=INK, ls="-", z=6):
    w, h = 0.24 * s, 0.27 * s
    kw = dict(color=col, lw=1.0, ls=ls, zorder=z, solid_capstyle="round")
    ax.add_patch(Rectangle((cx - w / 2 - 0.035 * s, cy - h / 2), w, h, fc="none", ec=col, lw=1.0, ls=ls, zorder=z))
    th = np.linspace(-np.pi / 2, np.pi / 2, 50)
    ax.plot(cx + w / 2 - 0.035 * s + 0.08 * s * np.cos(th), cy + 0.08 * s * np.sin(th), **kw)
    ax.plot([cx - w / 2 - 0.09 * s, cx + w / 2 + 0.02 * s], [cy - h / 2 - 0.035 * s] * 2, **kw)


def pencil(ax, cx, cy, s=1.0, col=INK, ls="-", z=6):
    """Line drawing of a pencil, tilted 35 degrees: body, ferrule band, sharpened tip."""
    a = np.deg2rad(35)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    L, w, tip = 0.46 * s, 0.075 * s, 0.11 * s
    c = np.array([cx, cy]) - u * (L + tip) / 2
    body = [c + v * w / 2, c + u * L + v * w / 2, c + u * (L + tip), c + u * L - v * w / 2, c - v * w / 2, c + v * w / 2]
    ax.plot(*np.array(body).T, color=col, lw=1.0, ls=ls, zorder=z, solid_joinstyle="round")
    for f in (0.12, 0.2):
        ax.plot(*np.array([c + u * L * f + v * w / 2, c + u * L * f - v * w / 2]).T, color=col, lw=0.8, ls=ls, zorder=z)
    ax.plot(*np.array([c + u * L + v * w / 2, c + u * L - v * w / 2]).T, color=col, lw=0.8, ls=ls, zorder=z)


def bubble(ax, cx, cy, text, dashed):
    col = MUTED if dashed else INK
    ls = (0, (2.4, 1.6)) if dashed else "-"
    ax.add_patch(FancyBboxPatch((cx - 0.27, cy - 0.12), 0.54, 0.24, boxstyle="round,pad=0.04,rounding_size=0.13",
                                fc="white", ec=col, lw=0.9, ls=ls, zorder=5))
    ax.plot([cx - 0.10, cx - 0.21, cx - 0.01], [cy - 0.155, cy - 0.30, cy - 0.155], color=col, lw=0.9, ls=ls,
            zorder=5)
    ax.add_patch(Rectangle((cx - 0.095, cy - 0.175), 0.08, 0.04, fc="white", ec="none", zorder=6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.5, color=col, zorder=7)


def main(out):
    rng = np.random.default_rng(5)
    fig = plt.figure(figsize=(7.2, 2.45))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-1.0, 9.0)
    ax.set_ylim(-0.55, 2.85)
    ax.set_aspect("equal")
    ax.axis("off")

    # trace with dashed window edges
    t, y = trace(rng)
    ax.plot(t, Y_TR + y, color="#3d3d3d", lw=0.4)
    for x in range(0, 9, 2):
        ax.plot([x, x], [-0.34, Y_EDGE], color=INK, lw=0.6, ls=(0, (3, 2)))
    for a, b, *_ in WIN:
        ax.text((a + b) / 2 + (0.6 if a == 6 else 0), -0.44, "2 s", ha="center", va="center", fontsize=6.3,
                color=MUTED)
    ax.text(-0.97, Y_TR, "MEG", fontsize=6.5, va="center", ha="left", color=MUTED)

    # zoom lines up to the frames
    for k, x in enumerate(range(0, 9, 2)):
        ax.plot([x, X[k]], [Y_EDGE, Y_ZOOM], color=FRAME, lw=0.7)
        ax.plot([X[k], X[k]], [Y_ZOOM, Y_TOP], color=FRAME, lw=0.7)

    cues = [None, ("*", "imagine using it"), ("**", "name it silently"), ("***", "name it aloud")]
    for k, (a, b, name, col) in enumerate(WIN):
        cx = (X[k] + X[k + 1]) / 2
        ax.text(cx, 2.62, name, ha="center", va="center", fontsize=8, color=col)
        ax.text(cx, 0.98, f"{a}–{b} s", ha="center", va="center", fontsize=6.3, color=MUTED)
        sx = cx if k == 0 else cx - 0.30
        ax.add_patch(Rectangle((sx - SIZE / 2, CY - SIZE / 2), SIZE, SIZE, fc="white", ec=INK, lw=1.0, zorder=3))
        if k == 0:
            pencil(ax, sx, CY, 1.15)
            continue
        cue, note = cues[k]
        ax.text(sx, CY - 0.05, cue, ha="center", va="center", fontsize=16, color=col, zorder=4)
        ix = cx + 0.55
        if k == 1:
            pencil(ax, ix, CY + 0.06, 0.95, col=col, ls=(0, (2, 1.5)))
        else:
            bubble(ax, ix, CY + 0.10, "pencil", dashed=(k == 2))
        ax.text(ix, CY - 0.33, note, ha="center", fontsize=5.8, color=MUTED)

    ax.text(-0.98, 2.84, "a", fontsize=10, fontweight="bold", va="top")
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=220)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
