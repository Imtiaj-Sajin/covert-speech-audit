"""Figure 2 of the audit paper: where KaraOne imagined-speech decoding comes from.

Band-power LDA, leave-one-block-out, group-mean accuracy as a multiple of chance with 95% interval,
for the imagined window of all trials, of the two EOG channels alone, of the rest window before the
prompt (no speech), and within each section of the session (phonemes first, words second), with the
EOG regressed out. Star: fixed-effects permutation p < 0.05; dagger: random-effects (Wilcoxon) p < 0.05
after Holm correction within the dataset (results/audit_corrected.csv).

    python code/make_karaone_figure.py paper_jne/fig_karaone.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
import figstyle

R = Path("results")
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#dedede"
IMAG, CONF = figstyle.NAVY, figstyle.TEAL
# label, file stem, analysis, colour, marker
COLS = [
    ("Imagined,\nall trials", "karaone_bandpower", "imagined", IMAG, "s"),
    ("Imagined,\n2 EOG\nchannels", "karaone_eog_bandpower", "imagined", CONF, "o"),
    ("Rest\nbefore\nprompt", "karaone_bandpower", "rest", CONF, "o"),
    ("Imagined,\nEOG\nremoved", "karaone_eogfree_bandpower", "imagined", IMAG, "s"),
    ("Imagined,\nphonemes", "karaone_eogfree_phonemes_bandpower", "imagined", IMAG, "s"),
    ("Rest,\nphonemes", "karaone_eogfree_phonemes_bandpower", "rest", CONF, "o"),
    ("Imagined,\nwords", "karaone_eogfree_words_bandpower", "imagined", IMAG, "s"),
]


def main(out):
    figstyle.update({"font.size": 9})
    corr = pd.read_csv(R / "audit_corrected.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, (lab, stem, an, col, mk) in enumerate(COLS):
        part = pd.read_csv(R / f"audit_{stem}_participants.csv")
        grp = pd.read_csv(R / f"audit_{stem}.csv")
        chance = grp.chance.iloc[0]
        v = 100 * part[part.analysis == an].acc.to_numpy() / chance
        m, h = v.mean(), tdist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        g = grp[grp.analysis == an].iloc[0]
        sig = g.p_perm < 0.05
        ax.errorbar(i, m, yerr=h, color=col, lw=1.3, capsize=0, zorder=2)
        ax.plot(i, m, marker=mk, ms=7, color=col, mfc=col if sig else "white", mew=1.4, zorder=3)
        c = corr[(corr.dataset == stem) & (corr.analysis == an)]
        if len(c) and c.p_wilcoxon_holm.iloc[0] < 0.05:
            ax.text(i + 0.12, m + h, "$\\dagger$", ha="left", va="bottom", fontsize=10)
        ax.text(i, 0.02, f"chance {chance:.0f}%", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=figstyle.MUTED, fontsize=7.5)
    ax.axhline(1, **figstyle.CHANCE, zorder=1)
    ax.set_xticks(range(len(COLS)), [c[0] for c in COLS], fontsize=8.5)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.6, len(COLS) - 0.4)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.12 * (hi - lo), hi)
    ax.set_ylabel("balanced accuracy / chance")
    h = [plt.Line2D([], [], color=IMAG, marker="s", ms=7, mfc="white", mew=1.4, lw=1.3, label="imagined window"),
         plt.Line2D([], [], color=CONF, marker="o", ms=7, mfc="white", mew=1.4, lw=1.3,
                    label="window or channels without imagined speech"),
         plt.Line2D([], [], color=INK, marker="o", ms=7, mfc=INK, ls="", label="$p<0.05$"),
         plt.Line2D([], [], color=INK, marker="o", ms=7, mfc="white", mew=1.4, ls="", label="$p\\geq0.05$")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.0, handlelength=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    figstyle.save(fig, out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
