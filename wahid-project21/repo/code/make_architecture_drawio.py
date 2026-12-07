"""AlignEEG and the confound-control framework as a native draw.io diagram (slab style).

Every box, slab, arrow, trace and equation is a native draw.io cell (math="1", LaTeX in \\( \\)), so the
figure stays editable. The two matrices are real: C (mean training covariance) and W = C^{-1/2} of one
participant and one fold, computed with exactly the steps of pooled.prepare, and embedded as PNG.

    PYTHONPATH=code python code/make_architecture_drawio.py
    python code/export_drawio.py framework/aligneeg_architecture.drawio \\
        framework/aligneeg_architecture.pdf framework/aligneeg_architecture_preview.png
"""
import base64
import math
import random
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "framework" / "aligneeg_architecture.drawio"
MATS = ROOT / "framework" / "arch_mats"
EPOCHS = ROOT / "derivatives" / "epochs"
SUBJECT, WINDOW, HELD_OUT = "sub-1002", (0.0, 2.0), 1   # picture window, block 1 held out


# =================================================================== real matrices
def make_mats():
    """C and W of pooled.prepare for SUBJECT, picture window, training blocks = block != HELD_OUT."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors as mc
    from scipy.linalg import fractional_matrix_power
    import folds

    d = folds.load(EPOCHS / f"{SUBJECT}.npz")
    t = d["times"]
    X = d["X"][..., (t >= WINDOW[0]) & (t < WINDOW[1])].astype(np.float32)
    fit_mask = d["block"] != HELD_OUT
    # the steps of pooled.prepare, kept explicit so that C and W can be saved
    prep = folds.FoldPrep().fit(X[fit_mask])
    Xs = np.zeros_like(X, dtype=np.float32)
    Xs[:, prep.good] = prep._scale(X[:, prep.good])
    keep = prep._ptp(Xs[:, prep.good]) <= prep.threshold
    R = Xs[fit_mask & keep].astype(np.float64)
    C = np.mean([x @ x.T / x.shape[1] for x in R], axis=0)
    C += 1e-3 * np.trace(C) / len(C) * np.eye(len(C))
    W = np.real(fractional_matrix_power(C, -0.5))

    div = mc.LinearSegmentedColormap.from_list("d", ["#6B7280", "#FFFFFF", "#B5172F"])
    off = ~np.eye(len(C), dtype=bool)
    info = {}
    for name, M in (("C", C), ("W", W)):
        v = float(np.percentile(np.abs(M[off]), 98))   # symmetric limits; the diagonal saturates
        f = plt.figure(figsize=(1.2, 1.2), dpi=200)
        ax = f.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.imshow(M, cmap=div, vmin=-v, vmax=v, interpolation="nearest", aspect="auto")
        f.savefig(MATS / f"{name}.png", dpi=200)
        plt.close(f)
        info[name] = v
    np.savez(MATS / "arch_mats.npz", C=C, W=W, good=prep.good, keep=keep, fit_mask=fit_mask)
    print(f"{SUBJECT}: window {WINDOW} s, held-out block {HELD_OUT}, {(fit_mask & keep).sum()} training trials "
          f"kept of {fit_mask.sum()}, {prep.good.sum()} good channels of {len(C)}; colour limits "
          + ", ".join(f"{k} +/-{v:.3f}" for k, v in info.items()))


# =================================================================== draw.io helpers (house kit)
BLUE_ST, GREEN_ST, LAV_ST = "#5B9BD5", "#7DB65E", "#5D4A9A"
INK = "#1A1A1A"
DOTS = ["#A374D5", "#5BB3EC", "#6CC24A", "#F5A54A"]
DOT_ST = ["#6A3FA0", "#2F7FBF", "#3F8F2A", "#C77419"]
RED_LOOP = "#8B1E3F"

cells = []
_id = [1]


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def esc(s):
    return escape(s, {'"': "&quot;", "\n": "&#xa;"})


def vertex(x, y, w, h, value="", style="", parent="1"):
    i = nid()
    cells.append(
        f'<mxCell id="{i}" value="{esc(value)}" style="{style}" vertex="1" parent="{parent}">'
        f'<mxGeometry x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" as="geometry"/></mxCell>')
    return i


def edge(pts, style="", value=""):
    """Edge from an explicit point list (native, fully editable)."""
    i = nid()
    (sx, sy), (tx, ty), mid = pts[0], pts[-1], pts[1:-1]
    arr = "".join(f'<mxPoint x="{x:.1f}" y="{y:.1f}"/>' for x, y in mid)
    cells.append(
        f'<mxCell id="{i}" value="{esc(value)}" style="{style}" edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry">'
        f'<mxPoint x="{sx:.1f}" y="{sy:.1f}" as="sourcePoint"/>'
        f'<mxPoint x="{tx:.1f}" y="{ty:.1f}" as="targetPoint"/>'
        + (f'<Array as="points">{arr}</Array>' if mid else "") +
        '</mxGeometry></mxCell>')
    return i


ARROW = ("endArrow=block;endFill=1;endSize=7;strokeWidth=2.2;strokeColor=#111111;"
         "rounded=1;arcSize=12;html=1;")
LINE = ARROW.replace("endArrow=block", "endArrow=none")
THIN = "endArrow=block;endFill=1;endSize=5;strokeWidth=1.4;strokeColor=#555555;html=1;"
DASH_RED = (f"endArrow=block;endFill=1;endSize=7;strokeWidth=2;strokeColor={RED_LOOP};"
            "dashed=1;dashPattern=6 4;rounded=1;arcSize=10;html=1;")
TXT = ("text;html=1;align=center;verticalAlign=middle;whiteSpace=wrap;"
       f"fontFamily=Helvetica;fontColor={INK};strokeColor=none;fillColor=none;")


def text(x, y, w, h, value, size=18, extra=""):
    return vertex(x, y, w, h, value, TXT + f"fontSize={size};" + extra)


def box(x, y, w, h, value, fill, stroke, size=19, extra=""):
    st = (f"rounded=1;arcSize=12;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
          f"strokeWidth=1.8;fontSize={size};fontFamily=Helvetica;fontColor={INK};shadow=0;" + extra)
    return vertex(x, y, w, h, value, st)


def m(tex):
    return r"\(" + tex + r"\)"


def image(x, y, w, h, svg_text, extra=""):
    b = base64.b64encode(svg_text.encode("utf-8")).decode()
    st = ("shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=1;aspect=fixed;"
          "html=1;image=data:image/svg+xml," + b + ";" + extra)
    return vertex(x, y, w, h, "", st)


def image_png(x, y, w, h, path, extra=""):
    b = base64.b64encode(Path(path).read_bytes()).decode()
    return vertex(x, y, w, h, "", "shape=image;imageAspect=0;html=1;image=data:image/png," + b + ";" + extra)


def mat_fig(cx, cy, name, png, img_w, img_h, lw=80):
    """The real matrix, centred at (cx, cy), with its symbol in bold above; no box."""
    image_png(cx - img_w / 2, cy - img_h / 2, img_w, img_h, MATS / png)
    text(cx - lw / 2, cy - img_h / 2 - 34, lw, 30, f"<b>{m(name)}</b>", 22)
    return cx - img_w / 2, cx + img_w / 2


LAYER = dict(input="#C8CCD2", conv="#2F4FD0", pool="#E34EE0", attn="#7FA8DC", linear="#3FAE5A",
             norm="#ECEFF2", output="#F0A03C")


def slab(x, y, w, h, fill, depth=12):
    st = ("shape=cube;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;darkOpacity=0.06;"
          f"darkOpacity2=0.12;fillColor={fill};strokeColor=#2B2F33;strokeWidth=1.1;size={depth};")
    return vertex(x, y, w, h, "", st)


def layer(cx, cy, kind, h, name, n=1, lw=120, size=18):
    """One layer centred at (cx, cy); n > 1 draws a stack of offset slabs. Name below. Returns (left, right)."""
    W_ = 30
    if n > 1:
        x0 = cx - (W_ + (n - 1) * 8) / 2
        for k in range(n):
            slab(x0 + k * 8, cy - h / 2 + (n - 1 - k) * 0, W_, h, LAYER[kind])
        left, right = x0, x0 + (n - 1) * 8 + W_
    else:
        slab(cx - W_ / 2, cy - h / 2, W_, h, LAYER[kind])
        left, right = cx - W_ / 2, cx + W_ / 2
    if name:
        text(cx - lw / 2, cy + h / 2 + 4, lw, 46, name, size, "verticalAlign=top;")
    return left, right


def prob_panel(x, y, w, h, label):
    box(x, y, w, h, "", "#FFFFFF", "#333333", extra="arcSize=18;strokeWidth=1.6;")
    text(x, y + 4, w, 40, f"<b>{m(label)}</b>", 24)
    d = 20
    gap = (h - 60) / 4
    for k in range(4):
        cy = y + 54 + k * gap + (gap - d) / 2
        vertex(x + (w - d) / 2, cy, d, d, "",
               f"ellipse;html=1;fillColor={DOTS[k]};strokeColor={DOT_ST[k]};strokeWidth=1.4;")


def trace(x0, x1, yc, color, seed, amp=5.0, sw=1.4):
    """Schematic signal trace (a drawn line, not data)."""
    rnd = random.Random(seed)
    pts, n = [], 70
    ph = [rnd.uniform(0, 6.28) for _ in range(4)]
    for k in range(n + 1):
        t = k / n
        yy = (amp * 0.55 * math.sin(2 * math.pi * 9 * t + ph[0])
              + amp * 0.35 * math.sin(2 * math.pi * 23 * t + ph[1])
              + amp * 0.25 * math.sin(2 * math.pi * 4 * t + ph[2])
              + rnd.gauss(0, amp * 0.25))
        pts.append((x0 + (x1 - x0) * t, yc + yy))
    edge(pts, f"endArrow=none;html=1;strokeColor={color};strokeWidth={sw};rounded=0;curved=0;")


def card(x, y, w, h, title, colour):
    """White card with a full-width coloured header band carrying the title in white."""
    box(x, y, w, h, "", "#FFFFFF", colour, extra="arcSize=3;strokeWidth=2;")
    box(x, y - 26, w, 42, f"<b>{title}</b>", colour, colour, 24,
        "arcSize=12;fontColor=#FFFFFF;align=left;spacingLeft=16;")


def prob_bars(x, y, w, h, label):
    """Class probabilities as a small bar chart; the arg-max bar in red."""
    box(x, y, w, h, "", "#FFFFFF", "#333333", extra="arcSize=8;strokeWidth=1.4;")
    text(x, y + 4, w, 34, f"<b>{m(label)}</b>", 22)
    vals = [0.35, 0.9, 0.5, 0.25]
    bw = (w - 26) / 4
    base = y + h - 14
    for k, v in enumerate(vals):
        bh = v * (h - 64)
        col = "#E3302F" if v == max(vals) else "#B8BEC6"
        vertex(x + 13 + k * bw + 1, base - bh, bw - 2, bh, "", f"rounded=0;html=1;fillColor={col};strokeColor=none;")
    edge([(x + 10, base), (x + w - 10, base)], "endArrow=none;html=1;strokeColor=#333333;strokeWidth=1;")


def module(x, y, w, h, title):
    """A framework module: white box, thin green border, bold title at the top."""
    box(x, y, w, h, "", "#FFFFFF", "#2B4EA8", extra="arcSize=6;strokeWidth=1.4;")
    text(x, y + 6, w, 30, f"<b>{title}</b>", 20)


# =================================================================== layout
def build():
    # --- legend ---------------------------------------------------------------
    lx = 760
    for kind, lab in (("input", "input"), ("norm", "norm"), ("pool", "pool"), ("linear", "linear"),
                      ("output", "output")):
        slab(lx, 20, 24, 22, LAYER[kind], 7)
        text(lx + 30, 19, 90, 24, lab, 18, "align=left;")
        lx += 46 + len(lab) * 10

    # --- input panel -----------------------------------------------------------
    IY = 170  # input card
    box(12, IY, 178, 420, "", "#FFFFFF", "#333333", extra="arcSize=6;strokeWidth=1.6;dashed=1;dashPattern=1 3;")
    image_png(30, IY + 10, 142, 142, ROOT / "paper_jne" / "assets" / "head_brain_rgba.png")
    text(12, IY + 156, 178, 40, "<b>" + m(r"X \in \mathbb{R}^{C \times T}") + "</b>", 22)
    for k, col in enumerate(["#E3302F", "#E0A800", "#2B4EA8"]):
        trace(26, 176, IY + 220 + k * 34, col, seed=21 + k)
    text(86, IY + 312, 30, 30, "<b>⋮</b>", 26)
    edge([(26, IY + 352), (176, IY + 352)], THIN)
    text(26, IY + 354, 150, 24, m("t"), 18, "align=right;")
    text(12, IY + 380, 178, 32, "MEG / EEG trial", 18, "fontStyle=2;")

    # --- panels ------------------------------------------------------------------
    PX, PW = 214, 1170
    card(PX, 84, PW, 300, "AlignEEG decoder", "#E3302F")
    card(PX, 438, PW, 252, "Confound-control framework", "#2B4EA8")

    # --- split from the input -------------------------------------------------
    CY = 214
    edge([(190, 380), (202, 380), (202, CY), (242, CY)], ARROW)
    edge([(202, 380), (202, 575), (230, 575)], ARROW)

    # --- AlignEEG chain -----------------------------------------------------------
    _, r_in = layer(262, CY, "input", 110, "training<br>blocks")
    l_nm, r_nm = layer(352, CY, "norm", 104, "scaling /<br>rejection")
    edge([(r_in + 3, CY), (l_nm - 3, CY)], THIN)
    lc, rc = mat_fig(462, CY, r"\boldsymbol{C}", "C.png", 74, 74)
    edge([(r_nm + 3, CY), (lc - 4, CY)], THIN)
    lw_, rw_ = mat_fig(590, CY, r"\boldsymbol{W} = \boldsymbol{C}^{-1/2}", "W.png", 74, 74, lw=150)
    edge([(rc + 4, CY), (lw_ - 4, CY)], THIN)
    l_pl, r_pl = layer(762, CY, "pool", 80, "bin means<br>25–100 ms")
    edge([(rw_ + 4, CY), (l_pl - 4, CY)], ARROW)
    text(rw_ + 4, CY - 42, l_pl - rw_ - 8, 36, m(r"\tilde X = W X"), 22)

    # candidates and their nested selection
    DB = (812, 102, 398, 266)  # dashed box x, y, w, h
    vertex(*DB, "", "rounded=1;arcSize=6;html=1;fillColor=none;strokeColor=#333333;dashed=1;"
                    "dashPattern=5 4;strokeWidth=1.5;")
    SX = 948
    l_st, r_st = layer(SX, CY + 4, "linear", 92, "", n=5)
    text(SX - 105, 108, 210, 26, "<b>11 candidate decoders</b>", 19)
    text(SX - 105, 132, 210, 24, "LDA / SVM / logistic", 18, "fontStyle=2;")
    edge([(r_pl + 4, CY), (l_st - 4, CY)], ARROW)
    SB = (1040, CY - 38, 160, 76)
    box(*SB, "inner<br>leave-one-<br>block-out", "#FDECEC", "#E3302F", 18, "arcSize=14;strokeWidth=1.6;")
    edge([(r_st + 3, CY), (SB[0] - 3, CY)], THIN)
    # selection loop: score -> back to the candidate stack (fitted inside the training blocks only)
    YL = 296
    sx = SB[0] + SB[2] / 2
    edge([(sx, SB[1] + SB[3]), (sx, YL), (SX, YL), (SX, CY + 4 + 46 + 4)], DASH_RED)
    text(SX - 60, YL + 8, 330, 40, m(r"m^* = \arg\max_m \mathrm{acc}_{\text{inner}}(m)"), 20,
         f"fontColor={RED_LOOP};")

    l_o, r_o = layer(1250, CY, "output", 44, m("m^*"), lw=60, size=20)
    edge([(SB[0] + SB[2] + 3, CY), (l_o - 3, CY)], THIN)
    PP = (1300, CY - 92, 64, 184)
    edge([(r_o + 3, CY), (PP[0] - 2, CY)], ARROW)
    prob_bars(*PP, r"\hat y")

    # --- confound-control modules ---------------------------------------------------
    MY, MH = 468, 202
    # permutation null
    module(230, MY, 240, MH, "Permutation null")
    text(232, MY + 50, 236, 80, m(r"p = \dfrac{1 + \#\{\mathrm{acc}^{(\pi)} \ge \mathrm{acc}\}}{1 + N}"), 15)
    text(232, MY + 140, 236, 30, "within blocks", 19, "fontStyle=2;")

    # checks
    module(484, MY, 398, MH, "Checks")
    tags = [("C1", "rest"), ("C2", "cue → imagined"), ("C3", "EOG"), ("C4", "overt → imagined"),
            (None, "causal filter"), (None, "drift (sections)")]
    for k, (tag, lab) in enumerate(tags):
        x = 492 + (k % 2) * 192
        y = MY + 46 + (k // 2) * 50
        box(x, y, 186, 40, "", "#F3F5FB", "#2B4EA8", extra="arcSize=20;strokeWidth=1.2;")
        if tag:
            box(x + 5, y + 6, 36, 28, f"<b>{tag}</b>", "#D6DDF0", "#2B4EA8", 17, "arcSize=30;strokeWidth=1;")
            text(x + 42, y, 144, 40, lab, 18)
        else:
            text(x, y, 186, 40, lab, 18)

    # leakage test
    module(896, MY, 262, MH, "Leakage test")
    rows = [("random<br>segments", {1, 4, 6, 10}), ("held-out<br>blocks", {8, 9, 10, 11})]
    for k, (lab, test) in enumerate(rows):
        y = MY + 44 + k * 50
        text(896, y, 100, 44, lab, 18, "align=right;")
        for j in range(12):
            x = 1006 + j * 11 + (j // 3) * 4   # three segments per trial
            fill = LAYER["output"] if j in test else LAYER["input"]
            vertex(x, y + 13, 10, 18, "", f"rounded=0;html=1;fillColor={fill};strokeColor=#2B2F33;strokeWidth=0.8;")
    text(898, MY + 138, 258, 60, m(r"\mathrm{ICC} = \dfrac{MS_B - MS_W}{MS_B + (k-1)\,MS_W}"), 16)

    # planted-signal sensitivity
    module(1172, MY, 194, MH, "Sensitivity")
    trace(1190, 1344, MY + 62, "#555555", seed=3, amp=4, sw=1.2)
    xs = [1190 + 154 * t / 60 for t in range(61)]
    edge([(x, MY + 62 + 10 * math.sin(2 * math.pi * 3 * (x - 1190) / 154)) for x in xs],
         "endArrow=none;html=1;strokeColor=#E0262A;strokeWidth=2;rounded=0;curved=1;")
    text(1176, MY + 86, 186, 52, "planted codes,<br>amplitude " + m("a"), 19)
    text(1176, MY + 144, 186, 40, m(r"a_{\min}"), 22)

    # --- decision: diamond and outcome badges ---------------------------------------------
    G = (1410, 286, 214, 178)
    vertex(*G, "", "rhombus;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#1A1A1A;strokeWidth=1.8;")
    text(G[0] + 30, G[1] + 46, G[2] - 60, 30, m(r"p_{\text{Holm}} < 0.05"), 19)
    text(G[0] + 30, G[1] + 76, G[2] - 60, 26, "checks pass", 17)
    text(G[0] + 30, G[1] + 100, G[2] - 60, 30, "planted codes<br>detected", 16)
    gy = G[1] + G[3] / 2
    edge([(PP[0] + PP[2], CY), (1392, CY), (1392, gy), (G[0] - 2, gy)], ARROW)
    edge([(PX + PW, 575), (1392, 575), (1392, gy)], LINE)
    gx = G[0] + G[2] / 2
    YES = (1650, 120, 190, 70)
    NO = (1650, 430, 190, 250)
    edge([(gx, G[1]), (gx, YES[1] + YES[3] / 2), (YES[0] - 2, YES[1] + YES[3] / 2)], ARROW, "yes")
    edge([(gx, G[1] + G[3]), (gx, NO[1] + 30), (NO[0] - 2, NO[1] + 30)], ARROW, "no")
    # yes badge
    box(*YES, "", "#2B4EA8", "#2B4EA8", extra="arcSize=50;")
    text(YES[0] + 8, YES[1], 40, YES[3], "✓", 30, "fontColor=#FFFFFF;fontStyle=1;")
    text(YES[0] + 44, YES[1], YES[2] - 50, YES[3], "<b>imagined speech</b>", 19, "fontColor=#FFFFFF;align=left;")
    # no badge: source tags
    box(NO[0], NO[1], NO[2], 60, "", "#E0A800", "#E0A800", extra="arcSize=50;")
    text(NO[0] + 8, NO[1], 40, 60, "✗", 30, "fontColor=#1A1A1A;fontStyle=1;")
    text(NO[0] + 44, NO[1], NO[2] - 50, 60, "<b>source reported</b>", 19, "align=left;")
    for k, lab in enumerate(["leakage", "articulation", "stimulus", "drift", "metric"]):
        y = NO[1] + 72 + k * 36
        box(NO[0] + 18, y, NO[2] - 36, 30, lab, "#FFF6D6", "#E0A800", 17, "arcSize=50;strokeWidth=1.2;")

    # --- credits ------------------------------------------------------------------
    text(12, 706, 1814, 24,
         "Head: illustration generated with an AI image tool and annotated by the authors. Matrices " + m("C") + ", " + m("W")
         + f": MEG participant {SUBJECT[4:]}, picture window 0–2 s, training blocks 2–10 (block {HELD_OUT} held out).",
         15, "fontColor=#888888;align=left;")

    xml = ('<mxfile host="drawio" type="device"><diagram id="aligneeg" name="AlignEEG architecture">'
           '<mxGraphModel dx="1840" dy="760" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
           'fold="1" page="1" pageScale="1" pageWidth="1840" pageHeight="740" math="1" shadow="0" background="#FFFFFF">'
           '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
           '</root></mxGraphModel></diagram></mxfile>')
    OUT.write_text(xml, encoding="utf-8")
    print(OUT, len(cells), "cells")


if __name__ == "__main__":
    import sys
    if "--no-mats" not in sys.argv or not (MATS / "C.png").exists():
        make_mats()
    build()
    if "--export" in sys.argv:  # vector PDF and preview with the repository's exporter; preview re-rendered at 300 dpi
        import subprocess
        import pymupdf
        pdf, png = OUT.with_suffix(".pdf"), OUT.with_name(OUT.stem + "_preview.png")
        subprocess.run([sys.executable, str(ROOT / "code" / "export_drawio.py"), str(OUT), str(pdf), str(png)],
                       check=True)
        pymupdf.open(pdf)[0].get_pixmap(dpi=300).save(png)
        print("preview", png)

