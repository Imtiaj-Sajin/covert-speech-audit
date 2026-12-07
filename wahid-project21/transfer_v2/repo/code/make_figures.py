"""Figures and the results table for the paper, from the CSVs in results/.

    python code/make_figures.py results archive/paper_final
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
CHANCE = 1 / 6
INK, MUTED, GRID, MARK = "#1f1f1f", "#6b6b6b", "#d9d9d9", "#2f5d8a"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def per_participant(path):
    d = pd.read_csv(path)
    return d.groupby("participant").balanced_acc.mean()


def dotplot(ax, groups, labels, horizontal=False):
    rng = np.random.RandomState(0)
    for i, vals in enumerate(groups):
        v = np.asarray(vals) * 100
        jitter = rng.uniform(-0.12, 0.12, len(v))
        pos, m = (i + jitter, v.mean())
        if horizontal:
            ax.scatter(v, pos, s=14, color=MARK, alpha=0.75, linewidths=0, zorder=3)
            ax.plot([m, m], [i - 0.28, i + 0.28], color=INK, lw=2, zorder=4)
        else:
            ax.scatter(pos, v, s=14, color=MARK, alpha=0.75, linewidths=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=2, zorder=4)
    line = ax.axvline if horizontal else ax.axhline
    line(CHANCE * 100, color=MUTED, lw=1, ls="--", zorder=2)
    ticks = range(len(groups))
    if horizontal:
        ax.set_yticks(ticks, labels)
        ax.set_xlabel("Balanced accuracy (%)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.invert_yaxis()
    else:
        ax.set_xticks(ticks, labels)
        ax.set_ylabel("Balanced accuracy (%)")
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# Fig. 2: each trial step, shrinkage LDA, leave-one-block-out
lda = pd.read_csv(R / "lda_s2.csv")
steps = ["baseline", "picture", "action", "silent", "overt"]
names = ["Baseline", "Picture", "Action", "Silent", "Overt"]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
dotplot(ax, [lda[lda.window == s].balanced_acc for s in steps], names)
ax.text(-0.45, CHANCE * 100 - 1.6, "chance", color=MUTED, ha="left", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_steps.pdf")

# Fig. 3: silent-naming decoders
methods = [
    ("Base SVM (reproduced)", None),
    ("Shrinkage LDA", None),
    ("Filter-bank tangent space", None),
    ("XDAWN tangent space", None),
    ("ShallowFBCSPNet", "m_shallow.csv"),
    ("ATCNet", "m_atcnet.csv"),
    ("Deep4Net", "m_deep4.csv"),
    ("EEGConformer", "m_conformer.csv"),
    ("Brainmagick (pooled)", None),
    ("Multi-step training, all steps", "m_multistep_all.csv"),
    ("Multi-step training, + overt", "m_multistep_overt.csv"),
    ("Multi-step training, + picture", "m_multistep_picture.csv"),
    ("EEGNet encoder", "dec_sil_plain.csv"),
    ("+ articulation projection", "dec_sil_artic.csv"),
    ("+ run/time adversaries", "dec_sil_adv.csv"),
    ("+ carryover penalty", "dec_sil_carry.csv"),
    ("Full model", "dec_sil_full.csv"),
]
rep = pd.read_csv(R / "reproduce_base.csv")
scr = pd.read_csv(R / "explore_silent.csv")
xd = pd.read_csv(R / "explore_pooled.csv")
bm = pd.concat([pd.read_csv(R / "bm_silent.csv"), pd.read_csv(R / "bm_silent_seeds1-4.csv")])
special = {
    "Base SVM (reproduced)": rep[rep.step == "silent"].set_index("participant").block_split,
    "Shrinkage LDA": lda[lda.window == "silent"].set_index("participant").balanced_acc,
    "Filter-bank tangent space": scr[scr.features == "fb_tangent"].set_index("participant").balanced_acc,
    "XDAWN tangent space": xd[xd.features == "xdawn"].set_index("participant").balanced_acc,
    "Brainmagick (pooled)": bm.groupby("participant").balanced_acc.mean(),
}
groups, labels, rows = [], [], []
for label, f in methods:
    if f is None:
        v = special[label]
    elif (R / f).exists():
        v = per_participant(R / f)
    else:
        continue
    if len(v) < 7:
        continue
    groups.append(v.values)
    labels.append(label)
    seeds = pd.read_csv(R / f).seed.nunique() if f else (5 if "Brainmagick" in label else 1)
    rows.append((label, 100 * v.mean(), 100 * v.min(), 100 * v.max(), int((v > CHANCE).sum()), seeds))
fig, ax = plt.subplots(figsize=(3.4, 0.25 * len(groups) + 0.7))
dotplot(ax, groups, labels, horizontal=True)
fig.tight_layout()
fig.savefig(OUT / "fig_methods.pdf")

print(pd.DataFrame(rows, columns=["method", "mean", "min", "max", "above", "seeds"]).round(1)
      .to_string(index=False))

# Fig. 4: temporal decoding profile (diagonal of the temporal generalisation matrix)
starts = np.load(R / "checks" / "tg_starts.npy")
tg = np.array([np.load(f) for f in sorted((R / "checks").glob("tg_sub-*.npy"))])
diag = np.array([np.diag(m) for m in tg]) * 100
centre = starts + 0.25
fig, ax = plt.subplots(figsize=(3.4, 1.9))
for t0, name in zip([0, 2, 4, 6], ["picture", "action", "silent", "overt"]):
    ax.axvline(t0, color=GRID, lw=0.8, zorder=1)
    ax.text(t0 + 1, ax.get_ylim()[1] if False else 39, name, ha="center", color=MUTED, fontsize=7)
ax.fill_between(centre, diag.min(0), diag.max(0), color=MARK, alpha=0.15, lw=0, zorder=2)
ax.plot(centre, diag.mean(0), color=MARK, lw=2, zorder=3)
ax.axhline(CHANCE * 100, color=MUTED, lw=1, ls="--", zorder=2)
ax.set_xlabel("Time from picture onset (s), 500 ms windows")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(10, 42)
ax.set_xlim(-0.5, 8)
fig.tight_layout()
fig.savefig(OUT / "fig_time.pdf")

# Validity-check table
chk = pd.read_csv(R / "checks" / "checks.csv").drop(columns="participant")
names = {"transfer_picture_to_silent": "C2: picture $\\rightarrow$ silent",
         "transfer_action_to_silent": "C2: action $\\rightarrow$ silent",
         "transfer_overt_to_silent": "C4: overt $\\rightarrow$ silent",
         "silent_last_second": "C2: silent, last second only",
         "noise_gaussian": "C3: Gaussian noise input",
         "noise_phase_random": "C3: phase-randomised input",
         "artic_components_only": "C4: articulation components only",
         "silent_same": "Silent naming (reference)"}
with open(OUT / "table_checks.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}lcc@{}}\n\\toprule\nCheck & Mean & Range \\\\\n\\midrule\n")
    for col, label in names.items():
        v = chk[col] * 100
        fh.write(f"{label} & {v.mean():.1f} & {v.min():.1f}--{v.max():.1f} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
