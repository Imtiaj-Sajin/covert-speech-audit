"""Figure 1, v3: the paradigm and what is decodable across the MEG trial (real data), and why segment
splits inflate accuracy.

(a) MEG delayed picture naming, line-art paradigm (picture, action imagery, silent naming, overt naming;
    2 s each) above the measured decoding time course on the same time axis: diagonal of the temporal
    generalisation matrices (results/checks/tg_sub-*.npy, 0.5-s windows, held-out blocks), thin lines one
    per participant (n = 7), thick line the mean coloured by trial window, band the 95% t interval.
(b) Group-mean temporal generalisation over the whole trial (train time x test time); colour from chance.
(c) Why segment splits leak: band-power spectra of the 1-s segments of three trials (illustration):
    siblings of one trial are near-identical, trials differ (high within-trial ICC).
(d) Participants with imagined speech significant under random segment splits and with blocks held out,
    three EEG corpora (numbers from the main results).

    python code/make_concept_figure_v3.py paper_jne/fig_concept_v3.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.stats import t as tdist

R = Path("results")
CH = 100 / 6
INK, MUTED, LIGHT = "#1a1a1a", "#707070", "#c4c4c4"
STIM, ACT, COVERT, ART = "#d7301f", "#5b9bd5", "#2b4ea8", "#e8742c"
WIN = [(0, 2, STIM, "Picture"), (2, 4, ACT, "Action imagery"), (4, 6, COVERT, "Silent naming"),
       (6, 8, ART, "Overt naming")]
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK})


def letter(fig, x, y, s):
    fig.text(x, y, s, fontsize=10, fontweight="bold", va="top")


def load_tg():
    starts = np.load(R / "checks" / "tg_starts.npy")
    tg = np.array([np.load(f) for f in sorted((R / "checks").glob("tg_sub-*.npy"))]) * 100
    return starts + 0.25, tg


# ------------------------------------------------------------------------------------------- paradigm
def bubble(ax, cx, cy, text, dashed, col):
    ls = (0, (2.2, 1.4)) if dashed else "-"
    ax.add_patch(FancyBboxPatch((cx - 0.34, cy - 0.17), 0.68, 0.34, boxstyle="round,pad=0.04,rounding_size=0.17",
                                fc="white", ec=col, lw=0.8, ls=ls, zorder=4))
    ax.plot([cx - 0.16, cx - 0.27, cx - 0.04], [cy - 0.21, cy - 0.40, cy - 0.21], color=col, lw=0.8, ls=ls, zorder=4)
    ax.add_patch(Rectangle((cx - 0.15, cy - 0.235), 0.10, 0.05, fc="white", ec="none", zorder=5))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=6.5, color=col, style="italic" if dashed else "normal",
            zorder=6)


def cup(ax, cx, cy, col, dashed=False, lw=0.9):
    ls = (0, (2.2, 1.4)) if dashed else "-"
    ax.add_patch(Rectangle((cx - 0.17, cy - 0.17), 0.28, 0.32, fc="none", ec=col, lw=lw, ls=ls, zorder=4))
    th = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ax.plot(cx + 0.11 + 0.10 * np.cos(th), cy - 0.01 + 0.10 * np.sin(th), color=col, lw=lw, ls=ls, zorder=4)


def paradigm(ax):
    y0, h, w = 0.35, 0.95, 1.30
    for a, b, col, name in WIN:
        cx = (a + b) / 2
        ax.add_patch(Rectangle((cx - w / 2, y0), w, h, fc="white", ec=INK, lw=0.8, zorder=3))
        ax.text(cx, y0 + h + 0.42, name, ha="center", va="bottom", fontsize=7.2, color=col, fontweight="bold")
        ax.text(cx, y0 + h + 0.12, "2 s", ha="center", va="bottom", fontsize=5.8, color=MUTED)
        # connectors to the time axis of the panel below
        ax.plot([cx - w / 2, a], [y0, -0.55], color=LIGHT, lw=0.5, zorder=1, clip_on=False)
        ax.plot([cx + w / 2, b], [y0, -0.55], color=LIGHT, lw=0.5, zorder=1, clip_on=False)
    cup(ax, 1.0, y0 + h / 2, INK, lw=1.0)
    cup(ax, 2.95, y0 + h / 2 + 0.05, ACT, dashed=True)
    ax.add_patch(FancyArrowPatch((3.33, y0 + 0.30), (3.25, y0 + 0.72), arrowstyle="-|>", mutation_scale=5,
                                 color=ACT, lw=0.7, connectionstyle="arc3,rad=0.5", zorder=5))
    bubble(ax, 5.05, y0 + h / 2 + 0.08, "cup", True, COVERT)
    bubble(ax, 7.05, y0 + h / 2 + 0.08, "cup", False, ART)
    for cx, s, col in [(3.0, "imagine using it", ACT), (5.0, "silently", COVERT), (7.0, "aloud", ART)]:
        ax.text(cx, y0 + 0.08, s, ha="center", va="bottom", fontsize=5.3, color=col, zorder=5)
    ax.text(-0.45, y0 + h / 2, "6 objects\n~50 reps", ha="right", va="center", fontsize=5.8, color=MUTED,
            linespacing=1.15)
    ax.set_xlim(-0.6, 8.1)
    ax.set_ylim(-0.55, 2.0)
    ax.axis("off")


def timecourse(ax, ctr, tg):
    diag = np.array([np.diag(m) for m in tg])
    n = diag.shape[0]
    mu = diag.mean(0)
    half = tdist.ppf(0.975, n - 1) * diag.std(0, ddof=1) / np.sqrt(n)
    for a, b, col, _ in WIN:  # thin window bars under the axis top
        ax.add_patch(Rectangle((a, 53.5), b - a, 1.6, fc=col, ec="none", clip_on=False))
    ax.fill_between(ctr, mu - half, mu + half, color="#9a9a9a", alpha=0.25, lw=0)
    for d in diag:
        ax.plot(ctr, d, color=LIGHT, lw=0.45, zorder=2)
    # mean coloured by trial window
    pts = np.c_[ctr, mu]
    seg = np.stack([pts[:-1], pts[1:]], 1)
    cols = []
    for x in ctr[:-1]:
        c = INK
        for a, b, col, _ in WIN:
            if a <= x < b:
                c = col
        cols.append(c)
    ax.add_collection(LineCollection(seg, colors=cols, lw=1.8, zorder=4, capstyle="round"))
    ax.axhline(CH, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax.text(8.05, CH, "chance", fontsize=5.8, color=MUTED, va="center")
    for x in (2, 4, 6):
        ax.axvline(x, color=LIGHT, lw=0.5, zorder=0)
    pk = [(0.45, "object\ncode", STIM), (6.75, "speech\nmovement", ART)]
    for x, s, col in pk:
        i = np.argmin(np.abs(ctr - x))
        ax.annotate(s, (ctr[i], mu[i] + 1), (ctr[i] + 0.55, mu[i] + 6), fontsize=5.8, color=col, va="bottom",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.5))
    ax.text(5.0, CH + 5.5, "at chance through imagery\nand silent naming", ha="center", fontsize=5.8,
            color=COVERT, linespacing=1.15)
    ax.set_xlim(-0.6, 8.1)
    ax.set_ylim(8, 55)
    ax.set_yticks([10, 20, 30, 40, 50])
    ax.set_xticks(range(0, 9, 2))
    ax.set_xlabel("Time from picture onset (s)", labelpad=1.5)
    ax.set_ylabel("Decoding accuracy (%)", labelpad=1.5)
    ax.text(-0.5, 51, f"MEG, held-out blocks, n = {n}", fontsize=5.8, color=MUTED)


# ------------------------------------------------------------------------------------------- TG matrix
def tgmap(ax, cax, ctr, tg):
    m = tg.mean(0)
    cmap = LinearSegmentedColormap.from_list("cn", ["#ffffff", "#fde0c5", "#f4a261", "#d7301f", "#6b0d0d"])
    im = ax.imshow(m, origin="lower", extent=(ctr[0] - 0.05, ctr[-1] + 0.05, ctr[0] - 0.05, ctr[-1] + 0.05),
                   cmap=cmap, vmin=CH, vmax=45, interpolation="bilinear", aspect="equal")
    for x in (0, 2, 4, 6, 8):
        ax.axvline(x, color=MUTED, lw=0.4, ls=(0, (2, 2)))
        ax.axhline(x, color=MUTED, lw=0.4, ls=(0, (2, 2)))
    for a, b, col, _ in WIN:  # window strips along both axes
        ax.add_patch(Rectangle((a, -0.95), b - a, 0.22, fc=col, ec="none", clip_on=False))
        ax.add_patch(Rectangle((-0.95, a), 0.22, b - a, fc=col, ec="none", clip_on=False))
    ax.set_xlim(-0.5, 7.9)
    ax.set_ylim(-0.5, 7.9)
    ax.set_xticks(range(0, 9, 2))
    ax.set_yticks(range(0, 9, 2))
    ax.tick_params(pad=6)
    ax.set_xlabel("Test time (s)", labelpad=1.5)
    ax.set_ylabel("Train time (s)", labelpad=1.5)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.text(0.9, 7.25, "picture code\nstays local", fontsize=5.6, color=INK, ha="left", va="top")
    ax.text(5.0, 1.0, "nothing generalises\ninto silent naming", fontsize=5.6, color=COVERT, ha="center")
    cb = plt.colorbar(im, cax=cax, ticks=[CH, 30, 45])
    cb.ax.set_yticklabels(["chance", "30", "45%"], fontsize=5.8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, width=0.5)


# ------------------------------------------------------------------------------------------- leakage
def leakage(ax):
    rng = np.random.default_rng(11)
    f = np.linspace(1, 40, 120)
    trial_cols = ["#e0a800", "#e8742c", "#8c510a"]
    base = 1 / f ** 0.9
    for tr in range(3):
        bump = (0.35 + 0.3 * tr) * np.exp(-((f - (9 + 4 * tr)) / 3.0) ** 2) + 0.15 * tr * np.exp(-((f - 22) / 5) ** 2)
        shape = np.log(base + 0.06 * bump + 0.01)
        for k in range(4):
            y = shape + 0.035 * np.convolve(rng.standard_normal(f.size), np.ones(7) / 7, "same")
            x0 = k * 1.15
            yy = (y - shape.min()) / (shape.max() - shape.min())
            ax.plot(x0 + (f - 1) / 39, 2.35 - tr * 1.05 + 0.75 * yy, color=trial_cols[tr], lw=0.9)
        ax.text(-0.15, 2.35 - tr * 1.05 + 0.38, f"trial {tr + 1}", ha="right", va="center", fontsize=5.8,
                color=trial_cols[tr])
    for k in range(4):
        ax.text(k * 1.15 + 0.5, 3.25, f"{k + 1} s", ha="center", fontsize=5.6, color=MUTED)
    ax.text(2.2, 3.62, "1-s segments", ha="center", fontsize=6.2)
    ax.text(2.2, -0.12, "frequency", ha="center", fontsize=5.6, color=MUTED, va="top")
    # brace: within-trial similarity
    ax.annotate("", (4.7, 3.05), (4.7, 2.35), arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.text(4.8, 2.72, "siblings\nalike:\nhigh ICC", fontsize=5.6, va="center", linespacing=1.1)
    ax.set_xlim(-0.9, 5.6)
    ax.set_ylim(-0.4, 3.8)
    ax.axis("off")


def slope(ax):
    data = [("FEIS", 21, 13, 2), ("KaraOne", 14, 13, 7), ("Chisco", 5, 5, 0)]
    cols = ["#7a7a7a", "#4d4d4d", "#1a1a1a"]
    for (name, n, rnd, held), c in zip(data, cols):
        y0, y1 = 100 * rnd / n, 100 * held / n
        ax.plot([0, 1], [y0, y1], color=c, lw=1.1, zorder=2)
        ax.scatter([0], [y0], s=22, color="#e0a800", ec=INK, lw=0.5, zorder=3)
        ax.scatter([1], [y1], s=22, color=COVERT, ec=INK, lw=0.5, zorder=3)
        ax.text(1.08, y1, f"{name}  {held}/{n}", fontsize=5.8, va="center", color=c)
        ax.text(-0.08, y0, f"{rnd}/{n}", fontsize=5.8, va="center", ha="right", color=c)
    ax.set_xlim(-0.45, 1.75)
    ax.set_ylim(-5, 108)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random\nsegments", "held-out\nblocks"], fontsize=6)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Participants with imagined\nspeech 'significant' (%)", labelpad=1.5, fontsize=6.3)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)


def main(out):
    ctr, tg = load_tg()
    fig = plt.figure(figsize=(7.2, 5.9))
    pa = fig.add_axes([0.075, 0.795, 0.86, 0.19])
    tc = fig.add_axes([0.075, 0.475, 0.86, 0.29])
    paradigm(pa)
    timecourse(tc, ctr, tg)
    tm = fig.add_axes([0.075, 0.07, 0.30, 0.31])
    cax = fig.add_axes([0.385, 0.12, 0.008, 0.21])
    tgmap(tm, cax, ctr, tg)
    lk = fig.add_axes([0.47, 0.07, 0.30, 0.32])
    leakage(lk)
    sl = fig.add_axes([0.84, 0.10, 0.10, 0.28])
    slope(sl)
    letter(fig, 0.01, 0.995, "a")
    letter(fig, 0.01, 0.415, "b")
    letter(fig, 0.44, 0.415, "c")
    letter(fig, 0.775, 0.415, "d")
    fig.text(0.075, 0.415, "Temporal generalisation, MEG", fontsize=7.2, fontweight="bold", va="top")
    fig.text(0.47, 0.415, "Why segment splits leak", fontsize=7.2, fontweight="bold", va="top")
    fig.text(0.80, 0.415, "Inflation, EEG", fontsize=7.2, fontweight="bold", va="top")
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + "_preview.png", dpi=180)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
