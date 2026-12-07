"""Figure 3: trial timelines of the four datasets, aligned on the onset of imagined speech, and the windows
used by the checks. Drawn after the paradigm strips of Zhao et al. 2026 (Nature Neuroscience, Fig. 1a,b):
thin timeline, dashed window edges, coloured window names, durations underneath, small cue icons
(screen, speaker, dashed bubble = imagined, solid bubble = spoken). Colours as in Figure 1a.
Times as in make_protocol_figure.py (dataset documentation, code/run_audit_all.sh).

    python code/make_protocol_figure_v2.py paper_jne/fig_protocol_v2.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Arc

INK, MUTED = "#1a1a1a", "#6b6b6b"
COL = {"rest": "#8c8c8c", "cue": "#d7301f", "other": "#3a7dc2", "imag": "#4b2a9e", "overt": "#e8742c"}
TAG = {"rest": "C1", "cue": "C2 source", "imag": "decoded", "overt": "C4 source", "other": ""}
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})

# (start, end, kind, name, icon, icon text) relative to imagined-speech onset (s)
ROWS = [
    ("MEG", "picture naming, 7 participants",
     [(-4.5, -4.0, "rest", "", None, ""), (-4.0, -2.0, "cue", "Picture", "picture", ""),
      (-2.0, 0.0, "other", "Action\nimagery", "action", ""), (0.0, 2.0, "imag", "Silent\nnaming", "think", "cup"),
      (2.0, 4.0, "overt", "Overt\nnaming", "say", "cup")]),
    ("FEIS", "EEG, 21 participants",
     [(-6.0, -1.0, "cue", "Stimulus (heard)", "hear", ""), (-1.0, 0.0, "other", "", None, ""),
      (0.0, 5.0, "imag", "Imagined", "think", "/i/"), (5.0, 10.0, "overt", "Spoken", "say", "/i/"),
      (10.0, 15.0, "rest", "Rest", "rest", "")]),
    ("KaraOne", "EEG, 14 participants",
     [(-7.0, -2.0, "rest", "Rest", "rest", ""), (-2.0, 0.0, "cue", "Prompt", "read", ""),
      (0.0, 5.0, "imag", "Imagined", "think", "/iy/"), (5.05, 7.05, "overt", "Spoken", "say", "/iy/")]),
    ("Chisco", "EEG, 5 participants",
     [(-6.0, -5.0, "rest", "", None, ""), (-5.0, 0.0, "cue", "Sentence (read)", "read", ""),
      (0.0, 3.3, "imag", "Imagined", "think", "…"), (3.3, 5.1, "rest", "Rest", "rest", "")]),
]

X0, X1 = -11.2, 15.4
FIG_W, FIG_H = 7.2, 5.3
AX = [0.0, 0.17, 1.0, 0.80]  # axes rectangle in figure fraction
SX = (X1 - X0) / (FIG_W * AX[2])  # seconds per inch
NROW = len(ROWS)
SY = (NROW + 0.25) / (FIG_H * AX[3])  # rows per inch


def ix(i):  # inches to x units
    return i * SX


def iy(i):  # inches to y units
    return i * SY


def screen(ax, cx, cy, w=0.26, col=INK, ls="-"):
    ax.add_patch(Rectangle((cx - ix(w / 2), cy - iy(w / 2 * 0.8)), ix(w), iy(w * 0.8), fc="white", ec=col, lw=0.8,
                           ls=ls, zorder=4))


def cup(ax, cx, cy, s=0.11, col=INK, ls="-"):
    w, h = ix(s), iy(s * 1.1)
    ax.add_patch(Rectangle((cx - w / 2 - ix(0.01), cy - h / 2), w, h, fc="none", ec=col, lw=0.8, ls=ls, zorder=5))
    th = np.linspace(-np.pi / 2, np.pi / 2, 30)
    ax.plot(cx + w / 2 - ix(0.01) + ix(0.035) * np.cos(th), cy + iy(0.035) * np.sin(th), color=col, lw=0.8, ls=ls,
            zorder=5)


def bubble(ax, cx, cy, text, dashed, col):
    w, h = 0.40, 0.20
    ls = (0, (2.2, 1.4)) if dashed else "-"
    ec = col if dashed else INK
    ax.add_patch(FancyBboxPatch((cx - ix(w / 2), cy - iy(h / 2)), ix(w), iy(h),
                                boxstyle=f"round,pad=0,rounding_size={ix(0.07)}", mutation_aspect=SY / SX,
                                fc="white", ec=ec, lw=0.8, ls=ls, zorder=4))
    tx = [cx - ix(0.06), cx - ix(0.12), cx + ix(0.0)]
    ty = [cy - iy(h / 2) + iy(0.005), cy - iy(h / 2 + 0.08), cy - iy(h / 2) + iy(0.005)]
    ax.add_patch(Polygon(list(zip(tx, ty)), closed=False, fc="white", ec=ec, lw=0.8, ls=ls, zorder=4))
    ax.plot([tx[0] + ix(0.01), tx[2] - ix(0.01)], [ty[0] + iy(0.004)] * 2, color="white", lw=1.4, zorder=5)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=6.6, color=ec, zorder=6)


def speaker(ax, cx, cy, col=INK):
    b = [(cx - ix(0.10), cy - iy(0.035)), (cx - ix(0.06), cy - iy(0.035)), (cx - ix(0.01), cy - iy(0.08)),
         (cx - ix(0.01), cy + iy(0.08)), (cx - ix(0.06), cy + iy(0.035)), (cx - ix(0.10), cy + iy(0.035))]
    ax.add_patch(Polygon(b, closed=True, fc="white", ec=col, lw=0.8, zorder=5))
    for r in (0.05, 0.09):
        ax.add_patch(Arc((cx + ix(0.01), cy), ix(2 * r), iy(2 * r), theta1=-50, theta2=50, color=col, lw=0.8,
                         zorder=5))


def icon(ax, kind, cx, cy, text, col):
    if kind == "picture":
        screen(ax, cx, cy)
        cup(ax, cx, cy)
    elif kind == "action":
        cup(ax, cx, cy, s=0.14, col=col, ls=(0, (2, 1.3)))
    elif kind == "read":
        screen(ax, cx, cy)
        for k, L in enumerate((0.16, 0.12, 0.14)):
            yy = cy + iy(0.05 - 0.05 * k)
            ax.plot([cx - ix(L / 2), cx + ix(L / 2)], [yy, yy], color=INK, lw=0.8, zorder=5)
    elif kind == "rest":
        screen(ax, cx, cy, col=MUTED)
        ax.text(cx, cy, "+", ha="center", va="center", fontsize=8, color=MUTED, zorder=5)
    elif kind == "hear":
        speaker(ax, cx, cy)
    elif kind == "think":
        bubble(ax, cx, cy + iy(0.03), text, True, col)
    elif kind == "say":
        bubble(ax, cx, cy + iy(0.03), text, False, col)


def main(out):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes(AX)
    ax.set_xlim(X0, X1)
    ax.set_ylim(-0.62, NROW - 0.30)
    ax.axis("off")

    for r, (name, sub, wins) in enumerate(ROWS):
        y = NROW - 1 - r
        yl = y - iy(0.14)  # timeline
        ax.text(X0 + 0.1, y + iy(0.12), name, fontsize=8.5, fontweight="bold", va="center")
        ax.text(X0 + 0.1, y - iy(0.04), sub, fontsize=6.5, color=MUTED, va="center")
        edges = sorted({w[0] for w in wins} | {w[1] for w in wins})
        for s, e, kind, label, ic, txt in wins:
            col = COL[kind]
            ax.plot([s, e], [yl, yl], color=col, lw=2.2 if kind == "imag" else 1.4, solid_capstyle="butt", zorder=3)
            xm = (s + e) / 2
            if label:
                ax.text(xm, y + iy(0.10), label, ha="center", va="center", fontsize=7, color=col, linespacing=1.0)
            if ic:
                icon(ax, ic, xm, y + iy(0.36), txt, col)
            if e - s >= 1:
                ax.text(xm, yl - iy(0.10), f"{e - s:g} s", ha="center", va="center", fontsize=6.2, color=MUTED)
            if TAG[kind] and e - s >= 1.5:
                ax.text(xm, yl - iy(0.23), TAG[kind], ha="center", va="center", fontsize=6.2, color=col,
                        style="italic")
        for x in edges:
            ax.plot([x, x], [yl - iy(0.05), yl + iy(0.12)], color=INK, lw=0.6, ls=(0, (2.5, 1.6)), zorder=2)

    # onset of imagined speech
    ax.plot([0, 0], [-0.55, NROW - 0.40], color=COL["imag"], lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    ax.text(0, NROW - 0.37, "onset of imagined speech", ha="center", va="bottom", fontsize=6.5,
            color=COL["imag"])

    # time axis
    ya = -0.55
    ax.plot([-7.5, 15], [ya, ya], color=INK, lw=0.7)
    for t in range(-5, 16, 5):
        ax.plot([t, t], [ya, ya - iy(0.04)], color=INK, lw=0.7)
        ax.text(t, ya - iy(0.08), f"{t}", ha="center", va="top", fontsize=7)
    ax.text(3.75, ya - iy(0.25), "Time from onset of imagined speech (s)", ha="center", va="top", fontsize=7.5)

    key = ("C1: the rest or pre-cue window must be at chance.   C2: a decoder trained on the cue must not transfer "
           "to the imagined window.\nC3: the EOG channels alone must not decode the imagined window (KaraOne, "
           "Chisco).   C4: a decoder trained on overt speech must not transfer.")
    fig.text(0.02, 0.025, key, fontsize=6.5, color=MUTED, va="bottom", linespacing=1.35)
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=220)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
