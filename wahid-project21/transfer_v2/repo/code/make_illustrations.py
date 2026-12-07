"""Illustrative figures: temporal generalisation map, trial-timeline decoding profile,
articulation sensor maps, and confusion matrices.

    python code/make_illustrations.py results derivatives/epochs data/zenodo_15789569/raw archive/paper_final
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import mne
import numpy as np

import articulation as ar
import folds
from train_brainmagick import sensor_positions

R, EP, RAW, OUT = (Path(a) for a in sys.argv[1:5])
CHANCE = 100 / 6
INK, MUTED, GRID, MARK = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#2f5d8a"
STEPS = [(0, "picture"), (2, "action"), (4, "silent"), (6, "overt")]
STEP_SHADE = ["#e8e8e8", "#c9c9c9", "#3a3a3a", "#8a8a8a"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
mne.set_log_level("ERROR")

starts = np.load(R / "checks" / "tg_starts.npy")
centre = starts + 0.25
TG = np.array([np.load(f) for f in sorted((R / "checks").glob("tg_sub-*.npy"))]) * 100


def step_strip(ax):
    """Trial timeline: one shaded bar per step with its name."""
    for (t0, name), c in zip(STEPS, STEP_SHADE):
        ax.add_patch(Rectangle((t0, 0), 2, 1, color=c, lw=0))
        ax.text(t0 + 1, 0.5, name, ha="center", va="center", fontsize=7,
                color="white" if name in ("silent", "overt") else INK)
    ax.set_xlim(-0.5, 8)
    ax.set_ylim(0, 1)
    ax.axis("off")


# --- Time profile with trial strip
fig, (a0, a1) = plt.subplots(2, 1, figsize=(3.4, 2.3), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 6], hspace=0.08))
step_strip(a0)
diag = np.array([np.diag(m) for m in TG])
for t0, _ in STEPS:
    a1.axvline(t0, color=GRID, lw=0.8, zorder=1)
a1.fill_between(centre, diag.min(0), diag.max(0), color=MARK, alpha=0.15, lw=0, zorder=2)
a1.plot(centre, diag.mean(0), color=MARK, lw=2, zorder=3)
a1.axhline(CHANCE, color=MUTED, lw=1, ls="--", zorder=2)
a1.text(7.95, CHANCE - 2.2, "chance", color=MUTED, fontsize=7, ha="right")
a1.set_xlabel("Time from picture onset (s), centre of 500 ms window")
a1.set_ylabel("Accuracy (%)")
a1.set_ylim(10, 45)
fig.savefig(OUT / "fig_time.pdf", bbox_inches="tight")

# --- Temporal generalisation map (mean over participants), diverging around chance
M = TG.mean(0)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(M, origin="lower", cmap="RdBu_r",
               norm=TwoSlopeNorm(vmin=10, vcenter=CHANCE, vmax=40),
               extent=[centre[0] - 0.05, centre[-1] + 0.05, centre[0] - 0.05, centre[-1] + 0.05])
for t0, name in STEPS:
    ax.axvline(t0, color="white", lw=0.6)
    ax.axhline(t0, color="white", lw=0.6)
    ax.text(t0 + 1, 8.15, name, ha="center", fontsize=6.5, color=MUTED)
ax.set_xlabel("Testing time (s)")
ax.set_ylabel("Training time (s)")
ax.set_xlim(-0.3, 8)
ax.set_ylim(-0.3, 8)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Accuracy (%); white = chance")
cb.outline.set_visible(False)
fig.savefig(OUT / "fig_tg.pdf", bbox_inches="tight")

# --- Articulation sensor maps: strongest overt-vs-silent component per participant
subs = sorted(EP.glob("sub-*.npz"))
fig, axes = plt.subplots(1, len(subs), figsize=(7.0, 1.35))
for ax, path in zip(axes, subs):
    d = folds.load(path)
    win = {n: folds.window(d["X"], d["times"], n) for n in ("silent", "overt")}
    prep = folds.FoldPrep().fit(win["silent"])
    Xo, ko = prep.transform(win["overt"])
    Xs, ks = prep.transform(win["silent"])
    C_o, C_b = ar._mean_cov(Xo[ko]), ar._mean_cov(Xs[ks])
    lam, W = ar._geig(C_o, C_b)
    pattern = C_b @ W[:, 0]
    pos = sensor_positions(RAW / path.stem.replace("sub-", ""))[prep.good]
    pos = (pos - 0.5) * 0.17  # unit square -> head-sized coordinates (m)
    mne.viz.plot_topomap(np.abs(pattern) / np.abs(pattern).max(), pos, axes=ax, show=False,
                         cmap="Blues", vlim=(0, 1), sphere=(0, 0, 0, 0.095), contours=0,
                         sensors=True, outlines="head")
    ax.set_title(f"{path.stem.replace('sub-', '')}\n$\\lambda$={lam[0]:.1f}", fontsize=7)
fig.savefig(OUT / "fig_artic.pdf", bbox_inches="tight")

# --- Confusion matrices (shrinkage LDA, all participants pooled), if predictions exist
panes = []
for w in ("picture", "silent", "overt"):
    ys, ps = [], []
    for path in subs:
        f = R / "preds" / f"lda_{w}_{path.stem}.npy"
        if not f.exists():
            break
        p = np.load(f)
        y = folds.load(path)["y"]
        ok = p >= 0
        ys.append(y[ok] - y.min()); ps.append(p[ok] - y.min())
    if len(ys) == len(subs):
        panes.append((w, np.concatenate(ys), np.concatenate(ps)))
if panes:
    fig, axes = plt.subplots(1, len(panes), figsize=(7.0, 2.2))
    for ax, (w, y, p) in zip(np.atleast_1d(axes), panes):
        cm = np.zeros((6, 6))
        for a, b in zip(y, p):
            cm[a, b] += 1
        cm = 100 * cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=50)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 30 else INK)
        ax.set_title(f"{w} (diagonal mean {np.diag(cm).mean():.1f}%)", fontsize=8)
        ax.set_xticks(range(6), [f"{c + 2}" for c in range(6)])
        ax.set_yticks(range(6), [f"{c + 2}" for c in range(6)])
        ax.set_xlabel("Predicted object code")
        ax.set_ylabel("True object code")
    fig.tight_layout()
    fig.savefig(OUT / "fig_confusion.pdf", bbox_inches="tight")
print("figures written to", OUT)

# --- Dumbbell: single-trial vs block-averaged accuracy per step (mean over participants)
import pandas as pd
avg_file = R / "avg_trials.csv"
if avg_file.exists():
    av = pd.read_csv(avg_file)
    order = ["picture", "action", "silent", "overt"]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for i, w in enumerate(order):
        s = av[av.window == w]
        a, b = 100 * s.single.mean(), 100 * s.averaged.mean()
        ax.plot([a, b], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([a], [i], s=36, color="white", edgecolor=MARK, lw=1.5, zorder=3)
        ax.scatter([b], [i], s=36, color=MARK, zorder=3)
        ax.text(max(a, b) + 1.2, i, f"{a:.1f} \u2192 {b:.1f}", va="center", fontsize=7,
                color=INK)
    ax.axvline(CHANCE, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(12, 58)
    ax.set_xlabel("Balanced accuracy (%)")
    ax.scatter([], [], s=36, color="white", edgecolor=MARK, lw=1.5, label="single trial")
    ax.scatter([], [], s=36, color=MARK, label="~5 trials averaged")
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_avg.pdf", bbox_inches="tight")

    # --- Participant x step heatmap (single trial), sequential single hue
    P = av.pivot(index="participant", columns="window", values="single")[order] * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    im = ax.imshow(P.values, cmap="Blues", vmin=CHANCE, vmax=50, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 35 else INK)
    ax.set_xticks(range(len(order)), order)
    ax.set_yticks(range(P.shape[0]), [s.replace("sub-", "") for s in P.index])
    ax.set_ylabel("Participant")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Accuracy (%); lightest = chance")
    cb.outline.set_visible(False)
    fig.savefig(OUT / "fig_participants.pdf", bbox_inches="tight")

# --- Forest plot: every silent-naming decoder, mean and bootstrap 95% CI, grouped by family
stats_file = R / "stats_silent.csv"
if stats_file.exists():
    st = pd.read_csv(stats_file)
    family = {"Base SVM (reproduced)": "Classical", "Shrinkage LDA": "Classical",
              "Filter-bank tangent space": "Classical", "XDAWN tangent space": "Classical",
              "ShallowFBCSPNet": "Deep networks", "ATCNet": "Deep networks",
              "Deep4Net": "Deep networks", "EEGConformer": "Deep networks",
              "Brainmagick (pooled)": "Pooled / multi-step",
              "Multi-step training, all steps": "Pooled / multi-step",
              "Multi-step training, + overt": "Pooled / multi-step",
              "Multi-step training, + picture": "Pooled / multi-step"}
    st["family"] = st.method.map(family).fillna("Proposed decoder")
    fams = ["Classical", "Deep networks", "Pooled / multi-step", "Proposed decoder"]
    fig, ax = plt.subplots(figsize=(3.4, 4.6))
    y, ticks, labels = 0, [], []
    for f in fams:
        sub = st[st.family == f]
        ax.text(10.6, y - 0.1, f, fontsize=7.5, fontweight="bold", color=INK, va="bottom")
        y += 0.9
        for _, r in sub.iterrows():
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=MARK, lw=1.6, solid_capstyle="round")
            ax.scatter([r["mean"]], [y], s=22, color=MARK, zorder=3)
            ticks.append(y)
            labels.append(r.method)
            y += 1
        y += 0.4
    ax.axvline(CHANCE, color=MUTED, lw=1, ls="--")
    ax.set_yticks(ticks, labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(10.5, 24)
    ax.set_xlabel("Silent-naming accuracy (%), mean and 95% CI")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_forest.pdf", bbox_inches="tight")
