"""JNE copy of make_paper_figures.py: the decoder of the MEG paper is labelled "confound-penalised EEGNet"
so that it is not confused with the aligned decoder of the JNE paper.

Composite, panel-lettered figures for the paper.

  fig_steps_composite.pdf   decoding over the trial
  fig_silent_composite.pdf  all decoders with 95% CI

    python code/make_jne_meg_figures.py results paper_jne
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import t as tdist, wilcoxon
import figstyle

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CH = 100 / 6
INK, MUTED, GRID, MARK, LIGHT = figstyle.INK, figstyle.MUTED, "#c8c8c8", figstyle.NAVY, "#9db0dc"
STEP_C = {"picture": "#f7c5c4", "action": "#d6ddf0", "silent": "#3b3b3b", "overt": "#f6e3a6"}
ORDER = ["picture", "action", "silent", "overt"]
figstyle.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})


def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def chance(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(CH, **figstyle.CHANCE, zorder=1)


# ================================================================ Figure: across the trial
starts = np.load(R / "checks" / "tg_starts.npy")
TG = np.array([np.load(f) for f in sorted((R / "checks").glob("tg_sub-*.npy"))]) * 100
diag = np.array([np.diag(m) for m in TG])
ctr = starts + 0.25
av = pd.read_csv(R / "avg_trials.csv")

fig = plt.figure(figsize=(7.16, 2.5))
ax = fig.add_subplot()
for k, (t0, name) in enumerate(zip([0, 2, 4, 6], ORDER)):
    ax.add_patch(Rectangle((t0, 56), 2, 4, color=STEP_C[name], lw=0, clip_on=False))
    ax.text(t0 + 1, 58, name, ha="center", va="center", fontsize=8.5,
            color="white" if name == "silent" else INK)
    ax.axvline(t0, color=GRID, lw=0.8, zorder=0)
ax.fill_between(ctr, diag.min(0), diag.max(0), color=figstyle.RED, alpha=0.12, lw=0)
for d in diag:
    ax.plot(ctr, d, color=figstyle.RED, lw=0.4, alpha=0.35)
ax.plot(ctr, diag.mean(0), color=figstyle.RED, lw=1.8)
chance(ax)
ax.set_xlim(-0.5, 8)
ax.set_ylim(8, 60)
ax.set_yticks([10, 20, 30, 40, 50])
ax.set_xlabel("Time from picture onset (s)")
ax.set_ylabel("Accuracy (%)")
ax.text(7.95, CH - 3.2, "chance", color=INK, fontsize=8.5, ha="right")
ax.annotate("picture code", xy=(0.45, 39), xytext=(1.2, 42), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.annotate("no object code", xy=(5.0, 16.5), xytext=(4.2, 27), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax.annotate("speech", xy=(6.5, 25.5), xytext=(6.9, 33), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))

figstyle.save(fig, OUT / "fig_steps_composite.pdf", bbox_inches="tight")

# ================================================================ Figure: silent naming
# The figure shows the decoders described in the Methods and AlignEEG; every variant tested, with the
# max-T correction over all of them, is in table_silent_stats.tex (Supplementary table S4).
fig = plt.figure(figsize=(3.9, 3.6))
ax = fig.add_subplot()
stats_file = R / "stats_silent.csv"
SHOWN = {"Base SVM (reproduced)": "Classical", "Shrinkage LDA": "Classical", "Tangent space": "Classical",
         "Filter-bank tangent space": "Classical", "XDAWN tangent space": "Classical",
         "EEGNet encoder": "Deep networks", "ShallowFBCSPNet": "Deep networks", "ATCNet": "Deep networks",
         "Deep4Net": "Deep networks", "EEGConformer": "Deep networks", "MEGConformer encoder": "Deep networks",
         "Latency-tolerant LDA": "Exploratory (post hoc)"}
SHORT = {"Multi-step training, all steps": "Multi-step, all steps", "Multi-step training, + overt": "Multi-step, + overt",
         "Multi-step training, + picture": "Multi-step, + picture", "+ articulation projection": "+ articulation proj.",
         "Latency-tolerant LDA, articulation removed": "  articulation removed",
         "Filter-bank tangent space": "Filter-bank tangent", "XDAWN tangent space": "XDAWN tangent",
         "EEGNet encoder": "EEGNet", "MEGConformer encoder": "MEGConformer"}
st = pd.read_csv(stats_file)  # from code/stats.py
shown = st[st.method.isin(SHOWN)].copy()
shown["family"] = shown.method.map(SHOWN)
up = pd.read_csv(R / "stats_upgrade.csv")
al = up[(up.step == "silent") & (up.method == "Aligned, nested selection")].assign(method="AlignEEG", family="AlignEEG")
shown = pd.concat([shown, al[["method", "mean", "ci_t_lo", "ci_t_hi", "family"]]])
y, ticks, labels = 0.0, [], []
for fam in ["Classical", "Deep networks", "AlignEEG", "Exploratory (post hoc)"]:
    sub = shown[shown.family == fam]
    ax.text(10.2, y + 0.1, fam, fontsize=8.5, fontweight="bold", va="center", color=INK, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    y += 1.0
    for _, r in sub.iterrows():
        col = figstyle.RED if fam == "AlignEEG" else MUTED if fam.startswith("Exploratory") else MARK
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
ax.set_xlabel("Silent naming (%), 95% CI over participants")
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)

figstyle.save(fig, OUT / "fig_silent_composite.pdf", bbox_inches="tight")
print("written")

# ================================================================ Table I from statistics
fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"
st = pd.read_csv(stats_file)
# rows grouped by max-T correction family (code/stats.py); descriptive names for every variant
FAM = {"confirmatory": "Planned decoders (correction family 1)",
       "secondary": "Secondary decoders and screening variants (correction family 2)",
       "exploratory": "Exploratory (correction family 3)"}
NAME = {"EEGNet encoder": "EEGNet", "+ articulation projection": "EEGNet + articulation projection",
        "+ run/time adversaries": "EEGNet + run/time adversaries", "+ carryover penalty": "EEGNet + carryover penalty",
        "Full model": "EEGNet, all three penalties", "MEGConformer encoder": "MEGConformer",
        "MEGConformer full model": "MEGConformer, all three penalties",
        "Brainmagick (pooled)": "Pooled MEG model (brainmagick)",
        "Multi-step training, all steps": "EEGNet trained on all steps",
        "Multi-step training, + overt": "EEGNet trained with overt naming",
        "Multi-step training, + picture": "EEGNet trained with the picture"}


def row(name, r, seeds=1):
    sup = f"$^{{{int(seeds)}}}$" if seeds > 1 else ""
    return (f"{name}{sup} & {r['mean']:.1f} [{r.ci_t_lo:.1f}, {r.ci_t_hi:.1f}] & {int(r.n_sig)}/7 & "
            f"{fmt_p(r.p_group_perm)} & {fmt_p(r.p_maxT)} & {fmt_p(r.p_random)} " r"\\" "\n")


with open(OUT / "table_silent_stats.tex", "w", newline="\n") as fh:
    fh.write(r"\begin{tabular}{@{}lccccc@{}}" "\n" r"\toprule" "\n"
             r"Decoder & Mean [95\% CI] & $p<.05$ & $p_\mathrm{FE}$ & $p_\mathrm{maxT}$ & $p_\mathrm{RE}$ \\" "\n")
    for fam, label in FAM.items():
        fh.write(r"\midrule" "\n" rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{label}}}}} \\" "\n")
        for _, r in st[st.family == fam].iterrows():
            name = NAME.get(r.method, SHORT.get(r.method, r.method)).replace("Screen:", "Screening:")
            fh.write(row(name, r, r.seeds))
    up = pd.read_csv(R / "stats_upgrade.csv")
    up = up[(up.step == "silent")]
    fh.write(r"\midrule" "\n" r"\multicolumn{6}{@{}l}{\emph{AlignEEG and its parts (own correction family)}} \\" "\n")
    for _, r in up.iterrows():
        fh.write(row({"Aligned, nested selection": "AlignEEG (nested selection)"}.get(r.method, r.method), r))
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
        ("Last second only (5--6\\,s)", "c2_last_second"),
        ("Surrogate: Gaussian noise$^{a}$", "draws:c3_gauss_d"),
        ("Surrogate: phase-randomised$^{a}$", "draws:c3_phase_d"),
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
        col = figstyle.RED if proposed else MARK
        jit = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
        ax.scatter(v, i + np.asarray(jit), s=9, color=col, alpha=0.45, lw=0, zorder=2)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=col, lw=2.2, zorder=3,
                solid_capstyle="butt")
    ax.axvline(ch, **figstyle.CHANCE, zorder=1)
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
figstyle.save(fig, Path("archive/paper_final") / "fig_validation.pdf", bbox_inches="tight")  # not in the JNE paper
print("validation figure written")
