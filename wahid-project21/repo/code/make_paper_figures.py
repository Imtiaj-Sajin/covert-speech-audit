"""Composite, panel-lettered figures for the paper.

  fig_steps_composite.pdf   (a) decoding over the trial, (b) single vs averaged, (c) participants
  fig_silent_composite.pdf  (a) all decoders with 95% CI, (b) temporal generalisation, (c) base vs
                            proposed decoder per step

    python code/make_paper_figures.py results archive/paper_final
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CH = 100 / 6
INK, MUTED, GRID, MARK, LIGHT = "#1f1f1f", "#6b6b6b", "#dedede", "#2f5d8a", "#9ecae1"
STEP_C = {"picture": "#dbe9f6", "action": "#fdebd3", "silent": "#3b3b3b", "overt": "#f6d5cf"}
ORDER = ["picture", "action", "silent", "overt"]
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})


def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def chance(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(CH, color="#b2182b", lw=0.9, ls="--", zorder=1)


# ================================================================ Figure: across the trial
starts = np.load(R / "checks" / "tg_starts.npy")
TG = np.array([np.load(f) for f in sorted((R / "checks").glob("tg_sub-*.npy"))]) * 100
diag = np.array([np.diag(m) for m in TG])
ctr = starts + 0.25
av = pd.read_csv(R / "avg_trials.csv")

fig = plt.figure(figsize=(7.16, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], width_ratios=[1.25, 1], hspace=0.55,
                      wspace=0.32)
ax = fig.add_subplot(gs[0, :])
for k, (t0, name) in enumerate(zip([0, 2, 4, 6], ORDER)):
    ax.add_patch(Rectangle((t0, 46), 2, 4, color=STEP_C[name], lw=0, clip_on=False))
    ax.text(t0 + 1, 48, name, ha="center", va="center", fontsize=8.5,
            color="white" if name == "silent" else INK)
    ax.axvline(t0, color=GRID, lw=0.8, zorder=0)
ax.fill_between(ctr, diag.min(0), diag.max(0), color=MARK, alpha=0.13, lw=0)
for d in diag:
    ax.plot(ctr, d, color=MARK, lw=0.4, alpha=0.35)
ax.plot(ctr, diag.mean(0), color=MARK, lw=2)
chance(ax)
ax.set_xlim(-0.5, 8)
ax.set_ylim(8, 50)
ax.set_yticks([10, 20, 30, 40])
ax.set_xlabel("Time from picture onset (s)")
ax.set_ylabel("Accuracy (%)")
ax.text(7.95, CH - 3.2, "chance", color="#b2182b", fontsize=8.5, ha="right")
ax.annotate("picture code", xy=(0.45, 39), xytext=(1.2, 42), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.annotate("no object code", xy=(5.0, 16.5), xytext=(4.2, 27), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.annotate("speech", xy=(6.5, 25.5), xytext=(6.9, 33), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
letter(ax, "a", dx=-0.065)

# (b) dumbbell
ax = fig.add_subplot(gs[1, 0])
for i, w in enumerate(ORDER):
    s = av[av.window == w]
    a, b = 100 * s.single.mean(), 100 * s.averaged.mean()
    ax.plot([a, b], [i, i], color=GRID, lw=4, solid_capstyle="round", zorder=1)
    ax.scatter([a], [i], s=40, color="white", edgecolor=MARK, lw=1.6, zorder=3)
    ax.scatter([b], [i], s=40, color=MARK, zorder=3)
    ax.text(max(a, b) + 1.5, i, f"{a:.0f}% → {b:.0f}%", va="center", fontsize=8.5)
chance(ax, horizontal=False)
ax.set_yticks(range(4), ORDER)
ax.invert_yaxis()
ax.set_xlim(12, 60)
ax.set_xlabel("Accuracy (%)")
ax.scatter([], [], s=40, color="white", edgecolor=MARK, lw=1.6, label="single trial")
ax.scatter([], [], s=40, color=MARK, label="~5 trials averaged")
ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
letter(ax, "b", dx=-0.25)

# (c) participants x steps
ax = fig.add_subplot(gs[1, 1])
P = av.pivot(index="participant", columns="window", values="single")[ORDER] * 100
im = ax.imshow(P.values, cmap="Blues", vmin=CH, vmax=50, aspect="auto")
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        v = P.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if v > 35 else INK)
ax.set_xticks(range(4), ORDER)
ax.set_yticks(range(P.shape[0]), [s.replace("sub-", "P") for s in P.index])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[20, 30, 40, 50])
cb.set_label("Accuracy (%)", fontsize=8.5)
cb.outline.set_visible(False)
letter(ax, "c", dx=-0.2)
fig.savefig(OUT / "fig_steps_composite.pdf", bbox_inches="tight")

# ================================================================ Figure: silent naming
fig = plt.figure(figsize=(6.75, 4.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1], hspace=0.5, wspace=0.55)

# (a) forest plot
ax = fig.add_subplot(gs[:, 0])
stats_file = R / "stats_silent.csv"
family = {"Base SVM (reproduced)": "Classical", "Shrinkage LDA": "Classical", "Tangent space": "Classical",
          "Filter-bank tangent space": "Classical", "XDAWN tangent space": "Classical",
          "ShallowFBCSPNet": "Deep networks", "ATCNet": "Deep networks", "Deep4Net": "Deep networks",
          "EEGConformer": "Deep networks", "Brainmagick (pooled)": "Pooled / multi-step",
          "Multi-step training, all steps": "Pooled / multi-step",
          "Multi-step training, + overt": "Pooled / multi-step",
          "Multi-step training, + picture": "Pooled / multi-step",
          "Latency-tolerant LDA": "Exploratory (post hoc)",
          "Latency-tolerant LDA, articulation removed": "Exploratory (post hoc)"}
SHORT = {"Multi-step training, all steps": "Multi-step, all steps", "Multi-step training, + overt": "Multi-step, + overt",
         "Multi-step training, + picture": "Multi-step, + picture", "+ articulation projection": "+ articulation proj.",
         "Latency-tolerant LDA": "Latency-tolerant LDA", "Latency-tolerant LDA, articulation removed": "  articulation removed",
         "Filter-bank tangent space": "Filter-bank tangent", "XDAWN tangent space": "XDAWN tangent"}
st = pd.read_csv(stats_file)  # from code/stats.py
# the figure shows every decoder except the screen members and the single-component Conformer variants
st = st[~st.method.str.startswith("Screen") & ~st.method.isin(
    ["MEGConformer + articulation", "MEGConformer + adversaries", "MEGConformer + carryover"])]
ci_note = "95% CI over participants"
st["family"] = st.method.map(family).fillna("Proposed decoder")
y, ticks, labels = 0.0, [], []
for fam in ["Classical", "Deep networks", "Pooled / multi-step", "Proposed decoder", "Exploratory (post hoc)"]:
    sub = st[st.family == fam]
    ax.text(10.2, y - 0.15, fam, fontsize=8.5, fontweight="bold", va="bottom", color=INK)
    y += 0.95
    for _, r in sub.iterrows():
        col = "#b8952e" if fam == "Proposed decoder" else MUTED if fam.startswith("Exploratory") else MARK
        ax.plot([r.ci_t_lo, r.ci_t_hi], [y, y], color=col, lw=1.8, solid_capstyle="round")
        ax.scatter([r["mean"]], [y], s=24, color=col, zorder=3)
        ticks.append(y)
        labels.append(SHORT.get(r.method, r.method))
        y += 1
    y += 0.5
ax.set_yticks(ticks, labels, fontsize=8.5)
ax.invert_yaxis()
chance(ax, horizontal=False)
ax.set_xlim(10, 24)
ax.set_xlabel(f"Silent naming (%), {ci_note}")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
letter(ax, "a", dx=-0.62, dy=1.01)

# (b) temporal generalisation
ax = fig.add_subplot(gs[0, 1])
M = TG.mean(0)
im = ax.imshow(M, origin="lower", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=10, vcenter=CH, vmax=40),
               extent=[ctr[0] - 0.05, ctr[-1] + 0.05, ctr[0] - 0.05, ctr[-1] + 0.05])
for t0 in (0, 2, 4, 6):
    ax.axvline(t0, color="white", lw=0.5)
    ax.axhline(t0, color="white", lw=0.5)
ax.add_patch(Rectangle((4, 4), 2, 2, fill=False, ec=INK, lw=1, ls="--"))
ax.text(5, 6.15, "silent", ha="center", fontsize=8.5, color=INK)
ax.set_xlabel("Test time (s)")
ax.set_ylabel("Train time (s)")
ax.set_xticks([0, 2, 4, 6, 8])
ax.set_yticks([0, 2, 4, 6, 8])
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[10, 17, 25, 40])
cb.set_label("Accuracy (%)", fontsize=8.5)
cb.outline.set_visible(False)
letter(ax, "b", dx=-0.32)

# (c) split violins, base SVM vs proposed decoder
ax = fig.add_subplot(gs[1, 1])
rep = pd.read_csv(R / "reproduce_base.csv")
dec = {"picture": "dec_picture.csv", "silent": "dec_sil_full.csv", "overt": "dec_overt.csv"}
for i, step in enumerate(dec):
    base = rep[rep.step == step].set_index("participant").block_split.sort_index() * 100
    prop = pd.read_csv(R / dec[step]).groupby("participant").balanced_acc.mean().sort_index() * 100
    for vals, side, col in ((base, -1, LIGHT), (prop, 1, MARK)):
        v = ax.violinplot(vals, positions=[i], widths=0.8, showextrema=False)
        for b in v["bodies"]:
            vv = b.get_paths()[0].vertices
            m = vv[:, 0].mean()
            vv[:, 0] = np.clip(vv[:, 0], -np.inf, m) if side < 0 else np.clip(vv[:, 0], m, np.inf)
            b.set_facecolor(col); b.set_edgecolor(INK); b.set_linewidth(0.5); b.set_alpha(0.9)
        ax.scatter(np.full(len(vals), i + 0.13 * side), vals, s=6, color=INK, zorder=3)
    p = wilcoxon(base.values, prop.values).pvalue
    star = "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    top = max(base.max(), prop.max()) + 3
    ax.plot([i - 0.22, i + 0.22], [top, top], color=INK, lw=0.7)
    ax.text(i, top + 0.6, star, ha="center", fontsize=8.5)
chance(ax)
ax.set_xticks(range(3), list(dec))
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(8, 66)
ax.fill_between([], [], color=LIGHT, label="base SVM")
ax.fill_between([], [], color=MARK, label="proposed")
ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1)
letter(ax, "c", dx=-0.32)
fig.savefig(OUT / "fig_silent_composite.pdf", bbox_inches="tight")
print("written")

# ================================================================ Table I from statistics
fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
st = pd.read_csv(stats_file)
st = st[~st.method.str.startswith("Screen")]  # screen members count in the correction, not shown
FAM = {"confirmatory": "Confirmatory", "secondary": "Secondary", "exploratory": "Exploratory"}
with open(OUT / "table_silent_stats.tex", "w", newline="\n") as fh:
    fh.write(r"\begin{tabular}{@{}lcccccc@{}}" "\n" r"\toprule" "\n"
             r"Decoder & Mean [95\% CI] & $p<.05$ & $p_\mathrm{perm}$ & $p_\mathrm{maxT}$ & $p_\mathrm{RE}$ & $\Delta_\mathrm{eq}$ \\" "\n")
    for fam, label in FAM.items():
        fh.write(r"\midrule" "\n" rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{label}}}}} \\" "\n")
        for _, r in st[st.family == fam].iterrows():
            seeds = f"$^{{{int(r.seeds)}}}$" if r.seeds > 1 else ""
            name = SHORT.get(r.method, r.method).replace("MEGConformer", "MEGConf.")
            fh.write(f"{name}{seeds} & {r['mean']:.1f} [{r.ci_t_lo:.1f}, {r.ci_t_hi:.1f}] & "
                     f"{int(r.n_sig)}/7 & {fmt_p(r.p_group_perm)} & {fmt_p(r.p_maxT)} & {fmt_p(r.p_random)} & "
                     f"{r.equiv_bound:.1f} " r"\\" "\n")
    fh.write(r"\bottomrule" "\n" r"\end{tabular}" "\n")
print("table written")

# ================================================================ Supplementary table: validity checks
# four candidate decoders, same folds, one permutation set (code/stats.py --checks); C3 and the
# random-subspace null of C4 summarised over independent draws (code/robust_checks.py, tangent_checks.py)
chk = pd.concat([pd.read_csv(R / "stats_checks.csv"), pd.read_csv(R / "stats_robust.csv")])
chk = chk.drop_duplicates(["decoder", "condition"], keep="last").set_index(["decoder", "condition"])
# silent naming of shrinkage LDA is the main-table decoder (preds/lda_silent), same permutations
chk.loc[("lda", "silent"), ["mean", "p_group_perm"]] = st.set_index("method").loc["Shrinkage LDA", ["mean", "p_group_perm"]].values
DEC = ["lda", "tangent", "fbtangent", "latency"]
ALIAS = {("lda", "c2_last_second"): "course_5.0", ("latency", "c2_last_second"): "win_5.0-6.0",
         ("lda", "c2_mid_second"): None, ("latency", "c2_mid_second"): None}


def one(dec, cond):
    cond = ALIAS.get((dec, cond), cond)
    src = "latency" if cond == "course_5.0" else dec  # fixed 1 s windows: LDA, computed in the latency run
    if cond is None or (src, cond) not in chk.index:
        return "-- & --"
    r = chk.loc[(src, cond)]
    return f"{r['mean']:.1f} & {fmt_p(r.p_group_perm)}"


def draws(dec, prefix):
    sub = chk.loc[dec]
    sub = sub[sub.index.str.startswith(prefix)]
    if not len(sub):
        return "-- & --"
    return f"{sub['mean'].mean():.1f} & {int((sub.p_group_perm < 0.05).sum())}/{len(sub)}"


ROWS = [("Silent naming", "silent"), ("C1: before the picture", "c1_prestimulus"),
        ("C2: picture $\\rightarrow$ silent", "c2_picture_to_silent"),
        ("C2: action $\\rightarrow$ silent", "c2_action_to_silent"),
        ("C2: last second (5--6\\,s)", "c2_last_second"),
        ("C3: Gaussian noise$^{a}$", "draws:c3_gauss_d"), ("C3: phase-randomised$^{a}$", "draws:c3_phase_d"),
        ("C4: overt $\\rightarrow$ silent", "c4_overt_to_silent"),
        ("C4: articulation only", "c4_articulation_only"),
        ("C4: random components$^{a}$", "draws:c4_random_d"),
        ("Articulation removed", "c4_articulation_removed"),
        ("Window 4.0--5.0\\,s", "win_4.0-5.0"), ("Window 4.5--6.0\\,s", "win_4.5-6.0"),
        ("Window mean removed", "dc_removed"), ("Speech before 6.2\\,s excluded", "speech_excl")]
with open(OUT / "table_checks.tex", "w", newline="\n") as fh:
    fh.write(r"\begin{tabular}{@{}lcccccccc@{}}" "\n" r"\toprule" "\n"
             r" & \multicolumn{2}{c}{Shrinkage LDA} & \multicolumn{2}{c}{Tangent space} & "
             r"\multicolumn{2}{c}{Filter-bank tangent} & \multicolumn{2}{c}{Latency-tolerant} \\" "\n"
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}" "\n"
             r"Condition & \% & $p$ & \% & $p$ & \% & $p$ & \% & $p$ \\" "\n" r"\midrule" "\n")
    for name, c in ROWS:
        cells = [draws(d, c[6:]) if c.startswith("draws:") else one(d, c) for d in DEC]
        fh.write(f"{name} & " + " & ".join(cells) + r" \\" "\n")
    fh.write(r"\bottomrule" "\n" r"\end{tabular}" "\n")
print("checks table written")

# ================================================================ Figure: validation and external data
# One panel per dataset (each has its own chance level); dots = participants (MegNIST: seeds),
# bar = mean. Gold = proposed decoder and its variants, blue = LDA and checks.
nieto = pd.read_csv(R / "nieto.csv")
PANELS = [
    ("MEG silent naming (chance 16.7%)", CH, [
        ("EEGNet, final", "csv", "final_plain.csv", True),
        ("Full model, final", "csv", "final_full.csv", True),
        ("Uncond. carryover", "csv", "val_carry_uncond.csv", True),
        ("Full, nested weight", "csv", "val_full_nested.csv", True),
    ]),
    ("Nieto EEG (chance 25%)", 25, [
        ("Pronounced", "nieto", "pronounced", False),
        ("Pronounced, EXG only", "nieto", "C4 pronounced, EXG only", False),
        ("Inner", "nieto", "inner", False),
        ("Inner, EXG only", "nieto", "C4 inner, EXG only", False),
        ("Visualised", "nieto", "visualised", False),
        ("Inner, EEGNet", "csv", "ext_nieto_plain.csv", True),
        ("Inner, full model", "csv", "ext_nieto_full.csv", True),
    ]),
    ("MegNIST (chance 10%)", 10, [
        ("LDA, 0-0.95 s", "megnist", "ext_megnist_lda.csv", False),
        ("EEGNet", "seeds", "ext_megnist_plain.csv", True),
        ("+ adversaries", "seeds", "ext_megnist_adv.csv", True),
    ]),
]


def values(kind, src):
    if kind == "csv":
        return pd.read_csv(R / src).groupby("participant").balanced_acc.mean().values * 100
    if kind == "nieto":
        return nieto[nieto.analysis == src].balanced_acc.values * 100
    if kind == "seeds":
        return pd.read_csv(R / src).balanced_acc.values * 100
    return pd.read_csv(R / src).balanced_acc.values * 100


fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=0.95,
                         width_ratios=[1, 1, 1]))
for k, (ax, (title, ch, rows)) in enumerate(zip(axes, PANELS)):
    for i, (label, kind, src, proposed) in enumerate(rows):
        v = values(kind, src)
        col = "#b8952e" if proposed else MARK
        jit = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
        ax.scatter(v, i + np.asarray(jit), s=9, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=col, lw=2.2, zorder=3,
                solid_capstyle="butt")
    ax.axvline(ch, color="#b2182b", lw=0.9, ls="--", zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Balanced accuracy (%)")
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    letter(ax, "abc"[k], dx=-0.15, dy=1.03)
axes[1].set_xlim(15, 95)
axes[2].set_xlim(5, 40)
fig.savefig(OUT / "fig_validation.pdf", bbox_inches="tight")
print("validation figure written")
