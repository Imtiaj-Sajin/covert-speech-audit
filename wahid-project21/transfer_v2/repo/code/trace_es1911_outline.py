"""Extract the skin outline and the outer skull line of the mesial sagittal head section of Eycleshymer &
Schoemaker (1911), A Cross-Section Anatomy, Key-figure III (public domain; Wikimedia Commons,
File:E&S_1911_C-S_key_III.png). Saves the traced curves in 1000-px image coordinates (y down) to
paper_jne/assets/es1911_outline.npz. Internal structures are traced by hand in make_fig1b_sources.py.

    python code/trace_es1911_outline.py path/to/E&S_1911_C-S_key_III.png
"""
import os
import sys

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def silhouette(path):
    im = Image.open(path).convert("L")
    s = 1000 / im.size[0]
    a = np.asarray(im.resize((1000, int(im.size[1] * s)))).astype(float)
    m = ndi.binary_fill_holes(ndi.binary_closing(a < 225, iterations=3))
    m = ndi.binary_opening(m, structure=np.ones((9, 9)))
    lab, n = ndi.label(m)
    return ndi.binary_fill_holes(lab == np.argmax(ndi.sum(m, lab, range(1, n + 1))) + 1)


def outline(mask, sigma):
    lines = contourpy.contour_generator(z=ndi.gaussian_filter(mask.astype(float), 2.0)).lines(0.5)
    xy = max(lines, key=len)  # (col, row)
    xy = np.column_stack([ndi.gaussian_filter1d(xy[:, k], sigma, mode="wrap") for k in (0, 1)])
    return xy


def open_at(xy, keep):
    """Drop points where keep is False and rotate so the remaining run is contiguous."""
    i0 = np.where(~keep)[0]
    if i0.size == 0:
        return xy
    xy = np.roll(xy, -(i0[-1] + 1), axis=0)
    keep = np.roll(keep, -(i0[-1] + 1))
    return xy[keep]


def main(path):
    m = silhouette(path)
    skin = outline(m, 9)
    skin = open_at(skin, skin[:, 1] < 752)
    sk = outline(ndi.binary_erosion(m, iterations=13), 10)
    keep = (sk[:, 1] < 300) | ((sk[:, 0] > 640) & (sk[:, 1] < 470))
    skull = open_at(sk, keep)
    out = os.path.join(os.path.dirname(__file__), "..", "paper_jne", "assets", "es1911_outline.npz")
    np.savez(out, skin=skin, skull=skull)
    print("saved", out, skin.shape, skull.shape)


if __name__ == "__main__":
    main(sys.argv[1])
