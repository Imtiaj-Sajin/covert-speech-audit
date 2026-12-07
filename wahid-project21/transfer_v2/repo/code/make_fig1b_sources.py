"""Figure 1b: where the decodable signal can come from. The head illustration of the original Figure 1
(paper_jne/assets/head_brain_rgba.png, AI-generated; disclose in the caption) with coloured dots and a
two-group legend, laid out after the vocal-tract panel of Zhao et al. 2026 (Nature Neuroscience, Fig. 1c).
The earlier traced 1911 version is kept in make_fig1b_sources_traced.py.

    python code/make_fig1b_sources.py paper_jne/fig1b_sources.pdf
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INK, MUTED = "#1a1a1a", "#7a7a7a"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
IMG = os.path.join(os.path.dirname(__file__), "..", "paper_jne", "assets", "head_brain_v2_rgba.png")
NPX = 1254  # image is NPX x NPX

SOURCES = [  # (label, colour, (x, y) in image px, y down)
    ("Visual cortex", "#d7301f", (1040, 440)),
    ("Auditory cortex", "#2a9d4b", (715, 392)),
    ("Speech motor cortex", "#4b2a9e", (548, 345)),
    ("Eyes (blinks, saccades)", "#e0a800", (268, 540)),
    ("Jaw muscles", "#e8742c", (520, 790)),
    ("Lips and tongue", "#8c3b1e", (205, 832)),
]


def draw_head(ax, x0, y0, w):
    """Place the head image with its lower-left corner at (x0, y0) and width w; returns px -> data map."""
    im = np.asarray(Image.open(IMG).convert("RGBA"))
    ax.imshow(im, extent=(x0, x0 + w, y0, y0 + w), interpolation="lanczos", zorder=2)
    return lambda px, py: (x0 + w * px / NPX, y0 + w * (1 - py / NPX))


def main(out):
    fig = plt.figure(figsize=(3.6, 2.45))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 3.6)
    ax.set_ylim(0, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")

    to = draw_head(ax, 0.02, 0.0, 2.38)
    for name, col, (px, py) in SOURCES:
        x, y = to(px, py)
        ax.scatter(x, y, s=46, color=col, edgecolor="white", linewidth=0.9, zorder=6)

    lx, ly = 2.32, 2.05
    for head, keys in [("Cortical", SOURCES[:3]), ("Non-neural", SOURCES[3:])]:
        ax.text(lx - 0.06, ly, head, fontsize=7.2, fontweight="bold", va="center")
        ly -= 0.19
        for name, col, _ in keys:
            ax.scatter(lx + 0.02, ly, s=26, color=col, edgecolor="white", linewidth=0.6)
            ax.text(lx + 0.11, ly, name, fontsize=6.6, va="center")
            ly -= 0.17
        ly -= 0.08

    ax.text(0.02, 2.43, "b", fontsize=10, fontweight="bold", va="top")
    fig.savefig(out, dpi=600)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=250)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
