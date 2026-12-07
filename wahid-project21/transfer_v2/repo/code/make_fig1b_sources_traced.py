"""Figure 1b: where the decodable signal can come from. Black line drawing of a mesial sagittal section of the
head, traced from Eycleshymer & Schoemaker (1911), A Cross-Section Anatomy, Key-figure III (public domain),
with coloured dots for the sources, laid out after the vocal-tract panel of Zhao et al. 2026 (Nature
Neuroscience, Fig. 1c). Skin and skull: code/trace_es1911_outline.py; internal structures traced by hand
below, in the 1000-px coordinates of the original (y down).

    python code/make_fig1b_sources.py paper_jne/fig1b_sources.pdf
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import splev, splprep

INK, MUTED = "#1a1a1a", "#7a7a7a"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
ASSET = os.path.join(os.path.dirname(__file__), "..", "paper_jne", "assets", "es1911_outline.npz")

# hand-traced structures, (x, y) in original image pixels; closed shapes repeat nothing, flag says closed
CEREBRUM = ([(272, 322), (263, 282), (274, 240), (298, 200), (340, 156), (400, 128), (470, 115), (550, 113),
             (622, 125), (690, 155), (750, 205), (793, 265), (816, 330), (822, 400), (810, 458), (786, 488),
             (752, 470), (740, 430), (712, 398), (668, 378), (620, 366), (585, 352), (560, 345), (520, 352),
             (480, 350), (440, 343), (380, 345), (320, 338)], True, 1.3)
CALLOSUM = ([(395, 306), (402, 272), (440, 252), (520, 243), (580, 252), (612, 280), (619, 310), (600, 318),
             (586, 292), (558, 276), (500, 272), (452, 278), (426, 294), (421, 314), (405, 322)], True, 0.9)
THALAMUS = ([(497, 322), (515, 303), (550, 300), (582, 315), (585, 338), (555, 348), (515, 345)], True, 0.7)
CEREBELLUM = ([(578, 386), (612, 372), (662, 378), (710, 396), (742, 430), (749, 480), (730, 515), (690, 531),
               (640, 528), (600, 510), (580, 472), (583, 430)], True, 1.1)
STEM_FRONT = ([(462, 352), (492, 384), (503, 430), (510, 490), (519, 545), (522, 610), (521, 690), (522, 752)],
              False, 1.0)
STEM_BACK = ([(560, 348), (572, 372), (588, 418), (578, 468), (561, 515), (552, 560), (556, 620), (558, 690),
              (560, 752)], False, 1.0)
NASAL = ([(252, 372), (300, 352), (362, 362), (420, 388), (452, 420), (446, 466), (400, 476), (322, 476),
          (270, 470), (248, 438)], True, 0.9)
PALATE = ([(258, 482), (330, 488), (400, 489), (432, 490), (446, 512), (447, 548), (438, 572)], False, 1.0)
TONGUE = ([(246, 546), (272, 522), (310, 505), (356, 498), (398, 510), (424, 540), (436, 585), (436, 630),
           (428, 668), (398, 692), (350, 700), (310, 688), (285, 660), (268, 612), (254, 574)], True, 1.1)
PHARYNX = ([(474, 400), (476, 470), (474, 540), (471, 620), (468, 700), (470, 765)], False, 0.9)
LARYNX = ([(437, 640), (445, 690), (452, 740), (455, 765)], False, 0.9)
MOUTH = ([(200, 538), (222, 537), (246, 540)], False, 0.9)
SULCI = [  # thin lines inside the cerebrum: cingulate, parieto-occipital, calcarine and a few gyral folds
    [(392, 300), (388, 262), (420, 228), (480, 212), (560, 210), (620, 222), (662, 246)],
    [(752, 220), (722, 262), (690, 306), (652, 346)],
    [(652, 346), (700, 372), (752, 392), (806, 410)],
    [(330, 172), (352, 200), (348, 232), (372, 250)],
    [(440, 130), (452, 165), (440, 196)],
    [(520, 118), (512, 150), (530, 178), (522, 200)],
    [(600, 128), (590, 162), (610, 190)],
    [(670, 150), (650, 186), (668, 216), (650, 240)],
    [(300, 260), (330, 282), (322, 312)],
    [(770, 300), (740, 330), (770, 358)],
    [(282, 230), (310, 236), (300, 268)],
    [(368, 150), (380, 182), (402, 196)],
    [(480, 116), (488, 148), (476, 176), (492, 196)],
    [(560, 114), (566, 150), (552, 180)],
    [(640, 132), (628, 170), (640, 198)],
    [(716, 178), (700, 210), (718, 236)],
    [(780, 250), (760, 278), (788, 296)],
    [(800, 352), (770, 368)],
    [(796, 440), (768, 425), (742, 446)],
    [(352, 312), (372, 290), (362, 268)],
    [(690, 330), (720, 352)],
]
VERTEBRAE = [(520, 560), (575, 625), (640, 690), (705, 750)]  # y extents of cervical bodies, x 480-512

SOURCES = [  # (label, colour, xy in image px, midline) - lateral areas shown at their projected position
    ("Visual cortex", "#d7301f", (782, 402), True),
    ("Auditory cortex*", "#2a9d4b", (565, 362), False),
    ("Speech motor cortex*", "#4b2a9e", (468, 236), False),
    ("Eyes (blinks, saccades)*", "#e0a800", (290, 318), False),
    ("Jaw-opening muscles", "#e8742c", (318, 718), True),
    ("Tongue", "#b23a7a", (360, 545), True),
    ("Lips", "#8c3b1e", (208, 548), True),
]


def T(xy, cx=0.0, cy=0.0, s=1.0):
    xy = np.asarray(xy, float)
    return cx + s * (xy[..., 0] - 520) / 300, cy - s * (xy[..., 1] - 430) / 300


def smooth(pts, closed=False, n=300):
    p = np.array(list(pts) + ([pts[0]] if closed else [])).T
    tck, _ = splprep(p, s=0, per=1 if closed else 0, k=min(3, p.shape[1] - 1))
    return np.array(splev(np.linspace(0, 1, n), tck)).T


def draw_head(ax, cx=0.0, cy=0.0, s=1.0, lw=1.0, detail=True):
    """Draw the traced section; s scales, lw scales all line widths."""
    d = np.load(ASSET)
    x, y = T(d["skin"], cx, cy, s)
    ax.plot(x, y, color=INK, lw=2.2 * lw, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    x, y = T(d["skull"], cx, cy, s)
    ax.plot(x, y, color=INK, lw=0.7 * lw, zorder=3)
    shapes = [CEREBRUM, CALLOSUM, CEREBELLUM, STEM_FRONT, STEM_BACK]
    if detail:
        shapes += [THALAMUS, PALATE, TONGUE, PHARYNX, LARYNX, MOUTH]
    for pts, closed, w in shapes:
        x, y = T(smooth(pts, closed), cx, cy, s)
        ax.plot(x, y, color=INK, lw=w * lw, solid_capstyle="round", zorder=3)
    if not detail:
        return
    for pts in SULCI:
        x, y = T(smooth(pts), cx, cy, s)
        ax.plot(x, y, color=INK, lw=0.55 * lw, solid_capstyle="round", zorder=3)
    for y0, y1 in VERTEBRAE:  # cervical vertebral bodies
        sq = smooth([(482, y0 + 4), (496, y0), (511, y0 + 4), (512, (y0 + y1) / 2), (511, y1 - 4), (496, y1),
                     (482, y1 - 4), (481, (y0 + y1) / 2)], closed=True)
        x, y = T(sq, cx, cy, s)
        ax.plot(x, y, color=INK, lw=0.7 * lw, zorder=3)
    # arbor vitae of the cerebellum: a few branching strokes
    for pts in [[(600, 450), (640, 440), (690, 425)], [(640, 440), (680, 470), (720, 480)],
                [(640, 440), (665, 400)], [(610, 450), (640, 495), (680, 512)]]:
        x, y = T(smooth(pts), cx, cy, s)
        ax.plot(x, y, color=INK, lw=0.5 * lw, zorder=3)


def main(out):
    fig = plt.figure(figsize=(3.6, 2.45))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(-1.62, 3.28)
    ax.set_ylim(-1.62, 1.71)
    ax.set_aspect("equal")
    ax.axis("off")

    draw_head(ax, s=1.3)
    for name, col, xy, mid in SOURCES:
        x, y = T(xy, s=1.3)
        ax.scatter(x, y, s=44, color=col if mid else "white", edgecolor=col, linewidth=1.6 if not mid else 0.7,
                   zorder=6)
        if mid:
            ax.scatter(x, y, s=44, facecolor="none", edgecolor="white", linewidth=0.7, zorder=7)

    lx, ly = 1.62, 1.35
    for head, keys in [("Cortical", SOURCES[:3]), ("Non-neural", SOURCES[3:])]:
        ax.text(lx - 0.08, ly, head, fontsize=7.2, fontweight="bold", va="center")
        ly -= 0.26
        for name, col, _, mid in keys:
            ax.scatter(lx + 0.03, ly, s=28, color=col if mid else "white", edgecolor=col,
                       linewidth=1.4 if not mid else 0.6)
            ax.text(lx + 0.15, ly, name.rstrip("*"), fontsize=6.8, va="center")
            ly -= 0.23
        ly -= 0.10
    ax.text(lx - 0.08, ly - 0.02, "Open circles: lateral sites,\nprojected onto the midline",
            fontsize=6.0, color=MUTED, va="top", linespacing=1.15)

    ax.text(-1.60, 1.69, "b", fontsize=10, fontweight="bold", va="top")
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=250)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
