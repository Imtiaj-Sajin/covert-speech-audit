"""Figure: AlignEEG against every decoder of the benchmark (docs/benchmark_plan.md).

One panel per condition. Each model is a dot at its mean single-trial balanced accuracy over the
participants it finished (rows: classical and Riemannian, braindecode task models, EEG foundation models);
AlignEEG is the violet line with its value; dashed line, chance. The best two models are labelled. While
the benchmark runs, models with fewer participants than the condition has are drawn hollow and the panel
title gives the count of complete models.

    python code/make_bench_figure.py paper_jne/fig_bench.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bench_results import CONDITIONS, summary

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#dedede"
FAM = [("classical", "classical and Riemannian", "#1baf7a", "s"),
       ("task", "braindecode task models", "#eda100", "o"),
       ("foundation", "EEG foundation models", "#e87ba4", "^")]
ALIGN = "#4a3aa7"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def panel(ax, tag, title, n_total, chance, letter):
    s, a = summary(tag)
    ok = s[s.status == "ok"]
    rng = np.random.RandomState(0)
    for k, (fam, _, col, mk) in enumerate(FAM):
        g = ok[ok.family == fam]
        y = 2 - k + rng.uniform(-0.18, 0.18, len(g))
        full = (g.n == n_total).to_numpy()
        ax.scatter(g["mean"][full], y[full], s=26, marker=mk, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(g["mean"][~full], y[~full], s=26, marker=mk, facecolor="none", edgecolor=col, linewidth=0.9,
                   zorder=3)
    for j, (_, r) in enumerate(ok.head(2).iterrows()):  # best two models, labels above and below
        k = [f for f, *_ in FAM].index(r.family)
        ax.annotate(r.model, (r["mean"], 2 - k), xytext=(0, 10 if j == 0 else -13), textcoords="offset points",
                    ha="center", fontsize=6.5, color=MUTED)
    ax.axvline(a.mean(), color=ALIGN, lw=1.8, zorder=2)
    ax.text(a.mean(), 2.62, f"AlignEEG {a.mean():.1f}%", color=INK, ha="center", fontsize=7.5)
    ax.axvline(chance, color="#b2182b", lw=0.9, ls="--", zorder=1)
    ax.set_yticks([2, 1, 0], ["classical", "task", "foundation"] if tag.startswith("karaone") else
                  ["classical", "task", ""])
    ax.set_ylim(-0.6, 2.9)
    ax.set_xlim(min(chance, ok["mean"].min()) - 3, max(a.mean(), ok["mean"].max()) + 4)
    done = int((ok.n == n_total).sum())
    ax.set_title(f"{title}  ({done} of {len(ok)} models complete)" if done < len(ok) else title,
                 fontsize=8.5, loc="left", color=INK)
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main(out):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    for ax, (tag, title, n, chance), letter in zip(axes.ravel(), CONDITIONS, "abcd"):
        panel(ax, tag, title, n, chance, letter)
    for ax in axes[1]:
        ax.set_xlabel("Balanced accuracy (%)")
    handles = [plt.Line2D([], [], marker=mk, ls="", color=col, markersize=6, label=lab) for _, lab, col, mk in FAM]
    handles.append(plt.Line2D([], [], color=ALIGN, lw=1.8, label="AlignEEG"))
    handles.append(plt.Line2D([], [], color="#b2182b", lw=0.9, ls="--", label="chance"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6)
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
