"""Concept figure: where decodable information comes from (hypothesis tested in the paper).

(a) Side view of the head with the candidate sources of decodable signal and their routes to the EEG and
    MEG sensors: stimulus responses (visual and auditory cortex), articulation (motor cortex, temporal and
    facial muscles), eye movements, and covert speech (dashed: the hypothesised source, bounded by planted
    signals). (b) The trial: which source is present in each window and where decoding rose or stayed at
    chance (schematic of figure time course). (c) The evaluation route: segments of one trial share band
    power (high within-trial ICC), so random splits put sibling segments in training and test; held-out
    blocks keep them apart.

    python code/make_concept_figure.py paper_jne/fig_concept.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

import figstyle

STIM, ART, COVERT, EYE, LEAK = figstyle.RED, figstyle.ORANGE, figstyle.NAVY, "#7a7a7a", figstyle.YELLOW
INK = figstyle.INK


def bez(points, codes=None):
    verts = np.array(points, float)
    if codes is None:
        codes = [Path.MOVETO] + [Path.CURVE4] * (len(points) - 1)
    return Path(verts, codes)


def arrow(ax, p, q, col, ls="-", rad=0.15, lw=1.3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=6))


def head(ax):
    # head profile facing right (forehead, nose, lips, chin, jaw, neck, back of the skull)
    P = [(0.12, 0.30), (0.05, 0.62), (0.18, 0.93), (0.48, 0.97), (0.74, 1.00), (0.88, 0.86), (0.86, 0.68),
         (0.86, 0.62), (0.95, 0.56), (0.89, 0.51), (0.90, 0.48), (0.93, 0.46), (0.88, 0.43), (0.90, 0.40),
         (0.91, 0.36), (0.86, 0.33), (0.80, 0.26), (0.70, 0.24), (0.62, 0.22), (0.58, 0.10), (0.56, 0.02),
         (0.30, 0.02), (0.30, 0.10), (0.28, 0.22), (0.12, 0.30)]
    from scipy.interpolate import splev, splprep
    P = np.array(P[:-1])
    tck, _ = splprep([P[:, 0], P[:, 1]], s=0.0008, per=True)
    xs, ys = splev(np.linspace(0, 1, 400), tck)
    ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fc="#fbf6f1", ec=INK, lw=1.0, zorder=1))
    # brain
    brain = Ellipse((0.47, 0.70), 0.62, 0.42, angle=4, fc="#efe9f2", ec="#8a7f92", lw=0.9, zorder=2)
    ax.add_patch(brain)
    regions = [((0.22, 0.70), 0.16, 0.20, STIM, "visual"), ((0.47, 0.58), 0.22, 0.10, STIM, "auditory"),
               ((0.58, 0.79), 0.07, 0.30, COVERT, "speech motor")]
    for (xy, w, h, col, _) in regions:
        e = Ellipse(xy, w, h, angle=-20 if "motor" in _ else 0, fc=col, alpha=0.28, ec=col, lw=0.8, zorder=3)
        e.set_clip_path(brain)
        ax.add_patch(e)
    # gyri hints
    for k in range(5):
        ax.add_patch(Ellipse((0.32 + 0.07 * k, 0.75), 0.05, 0.16, angle=-15, fill=False, ec="#c9bfcf", lw=0.6,
                             zorder=2, clip_path=brain))
    # eye, temporal muscle (fan) and lips/jaw (articulators)
    ax.add_patch(Ellipse((0.82, 0.60), 0.05, 0.03, fc="white", ec=INK, lw=0.8, zorder=4))
    ax.add_patch(Circle((0.828, 0.60), 0.009, fc=INK, zorder=5))
    ax.add_patch(Polygon([(0.55, 0.47), (0.70, 0.62), (0.74, 0.50), (0.66, 0.38)], closed=True, fc=ART, alpha=0.35,
                         ec=ART, lw=0.8, zorder=4))
    ax.add_patch(Ellipse((0.88, 0.415), 0.05, 0.035, fc=ART, alpha=0.5, ec=ART, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(0.66, 0.30), (0.74, 0.40), (0.80, 0.30)], closed=True, fc=ART, alpha=0.30, ec=ART,
                         lw=0.8, zorder=4))
    # EEG electrodes on the scalp and the MEG helmet arc
    th = np.linspace(0.18, 0.92, 9) * np.pi
    for t in th:
        x, y = 0.47 + 0.36 * np.cos(t), 0.66 + 0.33 * np.sin(t)
        ax.add_patch(Circle((x, y), 0.013, fc="#d9d9d9", ec=INK, lw=0.6, zorder=6))
    t2 = np.linspace(0.1, 0.95, 60) * np.pi
    ax.plot(0.47 + 0.47 * np.cos(t2), 0.64 + 0.44 * np.sin(t2), color=INK, lw=2.4, alpha=0.25, zorder=0)
    ax.text(0.47, 1.12, "EEG electrodes  ·  MEG sensors", ha="center", fontsize=7.5)


def panel_a(ax):
    """Illustrated head (paper_jne/assets/head_brain.png, left hemisphere, face to the left) with the sources
    annotated. Pixel coordinates of the structures were read off the asset."""
    img = plt.imread("paper_jne/assets/head_brain_rgba.png")
    H, W = img.shape[:2]
    ax.imshow(img, extent=(0, W, H, 0), zorder=1)
    # MEG helmet (arc outside the head) and EEG electrodes on the scalp
    t = np.linspace(np.deg2rad(198), np.deg2rad(350), 120)
    ax.plot(660 + 600 * np.cos(t), 450 + 520 * np.sin(t), color="#9a9a9a", lw=6, alpha=0.35, solid_capstyle="round",
            zorder=2)
    for x_, y_ in np.load("paper_jne/assets/electrodes.npy"):
        ax.add_patch(Circle((x_, y_), 20, fc="#e6e6e6", ec=INK, lw=0.8, zorder=4))
    ax.text(680, -95, "EEG electrodes  ·  MEG sensors (grey arc)", ha="center", fontsize=7.5)
    lab = dict(fontsize=7.5, va="center")
    # covert speech: speech motor cortex (dashed, not detected)
    ax.text(-660, 110, "covert speech\n(speech motor cortex;\nnot detected, bounded\nby planted signals)",
            color=COVERT, **lab)
    arrow(ax, (-60, 150), (540, 345), COVERT, ls="--", rad=-0.25)
    # stimulus: auditory and visual cortex
    ax.text(1300, 160, "stimulus: heard\nprompt (auditory\ncortex)", color=STIM, **lab)
    arrow(ax, (1290, 175), (770, 365), STIM, rad=0.25)
    ax.text(1300, 640, "stimulus: picture\nor text (visual\ncortex)", color=STIM, **lab)
    arrow(ax, (1290, 620), (1060, 430), STIM, rad=0.2)
    # eye movements
    ax.text(-660, 520, "eye movements\n(EOG)", color=EYE, **lab)
    arrow(ax, (-280, 525), (262, 535), EYE, rad=0.0)
    # articulation: temporalis, masseter, lips
    ax.text(-660, 860, "articulation\n(temporalis, masseter,\nlip muscles)", color=ART, **lab)
    arrow(ax, (-70, 815), (450, 590), ART, rad=-0.25)
    arrow(ax, (-70, 860), (560, 830), ART, rad=-0.12)
    arrow(ax, (-70, 900), (185, 850), ART, rad=0.05)
    ax.set_xlim(-670, 1720)
    ax.set_ylim(1240, -160)
    ax.set_aspect("equal")
    ax.axis("off")


def panel_b(ax):
    phases = [(0, 2, "#f7c5c4", "stimulus", STIM, "decoded"), (2, 5, "#d9d9d9", "imagined", COVERT, "at chance"),
              (5, 7, "#f6e3a6", "overt", ART, "decoded")]
    for a, b, fc, lab, col, res in phases:
        ax.add_patch(Rectangle((a, 0), b - a, 1, fc=fc, ec="white", lw=1.5))
        ax.text((a + b) / 2, 1.08, lab, ha="center", fontsize=7.5)
        ax.text((a + b) / 2, -0.17, res, ha="center", fontsize=7.5, color=col if res == "decoded" else INK)
    x = np.linspace(0, 7, 300)
    y = 0.28 + 0.45 * np.exp(-((x - 0.6) / 0.35) ** 2) + 0.55 * np.exp(-((x - 6.0) / 0.55) ** 2)
    ax.plot(x, y, color=figstyle.RED, lw=1.6)
    ax.axhline(0.28, **figstyle.CHANCE)
    ax.text(3.5, 0.18, "chance", fontsize=7, ha="center", va="top")
    ax.set_xlim(-0.1, 7.1)
    ax.set_ylim(-0.3, 1.2)
    ax.axis("off")
    ax.text(-0.25, 1.18, "b", fontfamily="cmb10", fontsize=12, va="top")
    ax.text(3.5, 1.24, "decoding across the trial", ha="center", fontsize=8)


def panel_c(ax):
    ax.text(-0.25, 1.18, "c", fontfamily="cmb10", fontsize=12, va="top")
    ax.text(2.4, 1.24, "evaluation: segments of a trial share band power", ha="center", fontsize=8)
    # one trial, four segments with near-identical power (high ICC)
    for k in range(4):
        ax.add_patch(FancyBboxPatch((0.2 + 0.85 * k, 0.78), 0.72, 0.28, boxstyle="round,pad=0.02",
                                    fc=LEAK, alpha=0.55, ec=INK, lw=0.6))
    ax.text(1.9, 0.68, "one trial, 1-s segments (high within-trial ICC)", ha="center", fontsize=7)
    # random split: siblings in train and test
    ax.text(0.0, 0.40, "random split", fontsize=7.5, va="center", ha="left")
    for k, (lab, fc) in enumerate([("train", "#ffffff"), ("test", LEAK), ("train", "#ffffff"), ("train", "#ffffff")]):
        ax.add_patch(Rectangle((1.6 + 0.62 * k, 0.30), 0.55, 0.2, fc=fc, ec=INK, lw=0.6))
        ax.text(1.6 + 0.62 * k + 0.275, 0.40, lab, ha="center", va="center", fontsize=6.5)
    ax.text(4.15, 0.40, "inflated", color=INK, fontsize=7.5, va="center")
    ax.text(0.0, 0.05, "held-out block", fontsize=7.5, va="center", ha="left")
    for k in range(4):
        ax.add_patch(Rectangle((1.6 + 0.62 * k, -0.05), 0.55, 0.2, fc="#d9d9d9", ec=INK, lw=0.6))
        ax.text(1.6 + 0.62 * k + 0.275, 0.05, "test", ha="center", va="center", fontsize=6.5)
    ax.text(4.15, 0.05, "honest", fontsize=7.5, va="center")
    ax.set_xlim(-0.1, 4.9)
    ax.set_ylim(-0.2, 1.2)
    ax.axis("off")


def main(out):
    figstyle.update({"font.size": 8.5})
    fig = plt.figure(figsize=(7.2, 3.9))
    a = fig.add_axes([0.0, 0.02, 0.56, 0.96])
    b = fig.add_axes([0.59, 0.54, 0.39, 0.38])
    c = fig.add_axes([0.59, 0.05, 0.39, 0.38])
    panel_a(a)
    fig.text(0.005, 0.90, "a", fontfamily="cmb10", fontsize=12, va="top")
    panel_b(b)
    panel_c(c)
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
