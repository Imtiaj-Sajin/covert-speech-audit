"""Shared figure style of the paper: engineering line-plot (pgfplots) look.

Computer Modern font, boxed axes with inward ticks on all sides, dotted major and minor grid, hollow
markers, one legend box on top. Colours by meaning, red and yellow first:
  RED    AlignEEG and the main result; positive controls
  YELLOW the baseline (published pipeline, shrinkage LDA); random segment splits
  NAVY   imagined speech with blocks held out
  GREY   not significant;  INK chance lines (dashed) and text
Co-plotted pairs pass the dataviz palette validator.

Use: figstyle.update(d) in place of plt.rcParams.update(d); figstyle.save(fig, path) in place of
fig.savefig(path), which boxes and grids every axes that has its axis on.
"""
import matplotlib
import matplotlib.pyplot as plt

RED, YELLOW, NAVY, TEAL, ORANGE = "#e3302f", "#e0a800", "#2b4ea8", "#17a2b8", "#e8742c"
GREY, INK, MUTED = "#a8a8a8", "#000000", "#4d4d4d"
CHANCE = dict(color=INK, lw=0.8, ls=(0, (4, 3)))

STYLE = {"font.family": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",  # fallback only for glyphs cmr10 lacks
         "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
         "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
         "legend.edgecolor": INK, "legend.fancybox": False, "lines.markeredgewidth": 1.3}


def update(d=None):
    if d:
        plt.rcParams.update({k: v for k, v in d.items() if k not in ("font.family",)})
    plt.rcParams.update(STYLE)


def finish(fig, minor=True):
    for ax in fig.axes:
        if not ax.axison or getattr(ax, "_no_box", False) or ax.get_label() == "<colorbar>":
            continue
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(INK)
            sp.set_linewidth(0.8)
        ax.tick_params(which="both", direction="in", top=True, right=True, colors=INK)
        if minor and ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
            try:
                ax.minorticks_on()
            except Exception:  # noqa: BLE001  (categorical axes)
                pass
        ax.grid(True, which="major", color="#9e9e9e", lw=0.5, ls=(0, (1, 2)))
        ax.grid(True, which="minor", color="#d4d4d4", lw=0.4, ls=(0, (1, 2)))
        ax.set_axisbelow(True)


def save(fig, path, **kw):
    finish(fig)
    fig.savefig(path, **kw)


update()
