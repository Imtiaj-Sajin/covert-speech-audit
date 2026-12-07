"""Neurophysiological figures from the cached epochs and saved results.

  fig_erf.pdf        evoked field (RMS over sensors) per object across the trial, with the
                     between-object effect size (eta^2) over time and eta^2 topomaps per step
  fig_band_topo.pdf  eta^2 of log band power between objects: rows = steps, columns = bands;
                     dots = sensors above the max-statistic permutation threshold (p < 0.05)
  fig_violin.pdf     split violins of participant accuracy, base pipeline vs proposed decoder

Effect size eta^2 = between-object sum of squares / total sum of squares (one-way ANOVA),
computed per participant and averaged. Null: object labels permuted within blocks.

    python code/make_neuro_figures.py derivatives/epochs data/zenodo_15789569/raw results archive/paper_final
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
import pandas as pd
from mne.filter import filter_data
from scipy.stats import wilcoxon

import folds
from train_brainmagick import sensor_positions

EP, RAW, R, OUT = (Path(a) for a in sys.argv[1:5])
SF = 200.0
N_PERM = 200
BANDS = {"θ 4–8 Hz": (4, 8), "α 8–13 Hz": (8, 13), "β 13–30 Hz": (13, 30), "γ 30–40 Hz": (30, 40)}
STEPS = {"picture": (0.0, 2.0), "action": (2.0, 4.0), "silent": (4.0, 6.0), "overt": (6.0, 8.0)}
TOPO_WIN = {"picture": (0.1, 0.5), "action": (2.0, 2.6), "silent": (4.2, 5.2), "overt": (6.1, 6.8)}
SHADE = {"picture": "#9ecae1", "action": "#fdd0a2", "silent": "#bdbdbd", "overt": "#fcbba1"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
OBJ_COLORS = ["#2f5d8a", "#5b8db8", "#9ab8d8", "#a63603", "#e6550d", "#fdae6b"]  # codes 2-4 / 5-7
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
mne.set_log_level("ERROR")


def eta2(X, y):
    """eta^2 along axis 0 (trials) for every remaining index."""
    grand = X.mean(0)
    ss_t = ((X - grand) ** 2).sum(0)
    ss_b = sum((y == c).sum() * (X[y == c].mean(0) - grand) ** 2 for c in np.unique(y))
    return ss_b / np.maximum(ss_t, 1e-30)


def perm_within(y, block, rng):
    y = y.copy()
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        y[i] = rng.permutation(y[i])
    return y


def scaled(d):
    """Robust per-sensor scaling on all trials (descriptive figures only); bad sensors -> NaN."""
    prep = folds.FoldPrep().fit(folds.window(d["X"], d["times"], "silent"))
    X = d["X"].astype(np.float64)
    med = np.median(X, axis=(0, 2), keepdims=True)
    q75, q25 = np.percentile(X, [75, 25], axis=(0, 2), keepdims=True)
    X = (X - med) / (q75 - q25)
    X[:, ~prep.good] = np.nan
    return X, prep.good


subs = sorted(EP.glob("sub-*.npz"))
pos = (sensor_positions(RAW / subs[0].stem.replace("sub-", "")) - 0.5) * 0.17
rng = np.random.RandomState(0)

# ---------------------------------------------------------------- per-participant computations
erf_rms, eta_t, eta_topo, band_eta, band_null = [], [], {}, {}, {}
for path in subs:
    d = folds.load(path)
    X, good = scaled(d)
    y, block, times = d["y"], d["block"], d["times"]
    # class-average evoked fields -> RMS over good sensors
    erf_rms.append(np.stack([np.sqrt(np.nanmean(np.nanmean(X[y == c], 0) ** 2, 0))
                             for c in np.unique(y)]))
    # eta^2 over time (mean over good sensors), 50 ms resolution
    Xd = X[..., ::10]
    bias = (len(np.unique(y)) - 1) / (len(y) - 1)  # expected eta^2 under the null
    eta_t.append(np.nanmean(eta2(Xd, y), 0) - bias)
    for step, (t0, t1) in TOPO_WIN.items():
        sel = (times >= t0) & (times < t1)
        eta_topo.setdefault(step, []).append(eta2(X[..., sel].mean(-1), y) - bias)
    # band power eta^2 and permutation null per step
    for bname, (lo, hi) in BANDS.items():
        Xb = filter_data(np.nan_to_num(X), SF, lo, hi, verbose=False)
        for step, (t0, t1) in STEPS.items():
            sel = (times >= t0) & (times < t1)
            P = np.log(np.var(Xb[..., sel], axis=-1) + 1e-12)
            P[:, ~good] = np.nan
            band_eta.setdefault((step, bname), []).append(eta2(P, y))
            band_null.setdefault((step, bname), []).append(
                np.array([eta2(P, perm_within(y, block, rng)) for _ in range(N_PERM)]))
    print("done", path.stem, flush=True)
tg_t = times[::10]

# ---------------------------------------------------------------- Fig: ERF + eta^2 + topomaps
fig = plt.figure(figsize=(7.0, 4.3))
gs = fig.add_gridspec(3, 4, height_ratios=[2.2, 0.35, 1.5], hspace=0.6, wspace=0.25)
ax = fig.add_subplot(gs[0, :])
for step, (t0, t1) in TOPO_WIN.items():
    ax.axvspan(t0, t1, color=SHADE[step], alpha=0.45, lw=0)
for (s0, s1), name in zip(STEPS.values(), STEPS):
    ax.axvline(s0, color=GRID, lw=0.8)
    ax.text(s0 + 1, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=8.5, color=INK)
rms = np.nanmean(erf_rms, 0)  # objects x time, mean over participants
for c in range(rms.shape[0]):
    ax.plot(times, rms[c], color=OBJ_COLORS[c], lw=1.1 if c < 3 else 1.1,
            ls="-" if c < 3 else "--", label=f"code {c + 2}")
ax.set_xlim(-0.5, 8)
ax.set_ylabel("RMS evoked field\n(robust-scaled)")
ax.legend(ncol=6, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.08))
ax.tick_params(labelbottom=False)
# eta^2 strip over time
ax2 = fig.add_subplot(gs[1, :], sharex=ax)
et = np.nanmean(eta_t, 0)[None]
ax2.imshow(et, aspect="auto", cmap="Reds", extent=[tg_t[0], tg_t[-1], 0, 1],
           vmin=np.percentile(et, 5), vmax=np.percentile(et, 99.5))
ax2.set_yticks([])
ax2.set_xlabel("Time from picture onset (s)")
ax2.text(-0.48, 0.5, "η²", va="center", fontsize=8.5)
# topomaps
vmax = max(np.nanmean(v, 0).max() for v in eta_topo.values())
for i, (step, vals) in enumerate(eta_topo.items()):
    a = fig.add_subplot(gs[2, i])
    a.set_facecolor(SHADE[step] + "40")
    m = np.nanmean(vals, 0)
    ok = ~np.isnan(m)
    im, _ = mne.viz.plot_topomap(np.clip(m[ok], 0, None), pos[ok], axes=a, show=False, cmap="Reds",
                                 vlim=(0, vmax), sphere=(0, 0, 0, 0.095), contours=4,
                                 sensors=True)
    t0, t1 = TOPO_WIN[step]
    a.text(0, -0.118, f"{step} {t0:.1f}–{t1:.1f} s", ha="center", va="top", fontsize=8.5,
           transform=a.transData)
cax = fig.add_axes([0.92, 0.08, 0.012, 0.22])
cb = fig.colorbar(im, cax=cax)
cb.set_label("η² above chance", fontsize=8.5)
cb.outline.set_visible(False)
fig.savefig(OUT / "fig_erf.pdf", bbox_inches="tight")

# ---------------------------------------------------------------- Fig: band x step topomap grid
fig, axes = plt.subplots(len(STEPS), len(BANDS), figsize=(3.2, 3.7))
vmax = max(np.nanmean(band_eta[k], 0).max() - np.nanmean(band_null[k], (0, 1)).min()
           for k in band_eta)
for i, step in enumerate(STEPS):
    for j, bname in enumerate(BANDS):
        a = axes[i, j]
        null = np.nanmean(band_null[(step, bname)], 0)      # perms x sensors (group mean)
        base = np.nanmean(null, 0)                          # chance level per sensor
        obs = np.nanmean(band_eta[(step, bname)], 0) - base
        thr = np.percentile(np.nanmax(null - base, axis=1), 95)  # max-statistic threshold
        ok = ~np.isnan(obs)
        sig = (obs > thr)[ok]
        im, _ = mne.viz.plot_topomap(np.clip(obs[ok], 0, None), pos[ok], axes=a, show=False, cmap="viridis",
                                     vlim=(0, vmax), sphere=(0, 0, 0, 0.095), contours=0,
                                     sensors=False, mask=sig,
                                     mask_params=dict(marker="o", markerfacecolor="white",
                                                      markeredgecolor="black", markersize=3))
        if i == 0:
            a.set_title(bname.replace(" ", chr(10), 1), fontsize=8.5)
        if j == 0:
            a.text(-0.16, 0, step, rotation=90, ha="center", va="center", fontsize=8.5,
                   transform=a.transData)
cax = fig.add_axes([0.93, 0.3, 0.015, 0.4])
cb = fig.colorbar(im, cax=cax)
cb.set_label("η² above chance (log band power)", fontsize=8.5)
cb.outline.set_visible(False)
fig.savefig(OUT / "fig_band_topo.pdf", bbox_inches="tight")

# ---------------------------------------------------------------- Fig: split violins
rep = pd.read_csv(R / "reproduce_base.csv")
dec = {"picture": "dec_picture.csv", "silent": "dec_sil_full.csv", "overt": "dec_overt.csv"}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for i, step in enumerate(dec):
    base = rep[rep.step == step].set_index("participant").block_split.sort_index() * 100
    prop = pd.read_csv(R / dec[step]).groupby("participant").balanced_acc.mean().sort_index() * 100
    for vals, side, col in ((base, -1, "#9ecae1"), (prop, 1, "#2f5d8a")):
        v = ax.violinplot(vals, positions=[i], widths=0.8, showextrema=False)
        for b in v["bodies"]:
            verts = b.get_paths()[0].vertices
            mid = np.mean(verts[:, 0])
            verts[:, 0] = np.clip(verts[:, 0], -np.inf, mid) if side < 0 else np.clip(verts[:, 0], mid, np.inf)
            b.set_facecolor(col)
            b.set_edgecolor(INK)
            b.set_linewidth(0.6)
            b.set_alpha(0.85)
        ax.scatter(np.full(len(vals), i + 0.12 * side), vals, s=7, color=INK, zorder=3)
        ax.plot([i + 0.02 * side, i + 0.32 * side], [vals.median()] * 2, color=INK, lw=1, ls="--")
    p = wilcoxon(base.values, prop.values).pvalue
    star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    top = max(base.max(), prop.max()) + 3
    ax.plot([i - 0.2, i + 0.2], [top, top], color=INK, lw=0.8)
    ax.text(i, top + 0.5, star, ha="center", fontsize=8.5)
ax.axhline(100 / 6, color="#b2182b", lw=1, ls="--")
ax.set_xticks(range(len(dec)), list(dec))
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(5, 65)
ax.fill_between([], [], color="#9ecae1", label="base pipeline (SVM)")
ax.fill_between([], [], color="#2f5d8a", label="proposed decoder")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
fig.savefig(OUT / "fig_violin.pdf", bbox_inches="tight")
print("written: fig_erf, fig_band_topo, fig_violin")
