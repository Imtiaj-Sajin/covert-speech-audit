"""Figure 1 of the audit paper: trial timelines of the five datasets and the windows of each check.

Each row is one dataset's trial, aligned on the onset of imagined speech (0 s). Windows: rest or
pre-cue (C1), cue or prompt (positive control; source of C2 transfer), imagined speech (decoded),
overt speech (positive control; source of C4 transfer). Times from the dataset documentation and
the window definitions in code/run_audit_all.sh.

    python code/make_protocol_figure.py paper_jne/fig_protocol.pdf
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import figstyle

INK, MUTED = "#1f1f1f", "#6b6b6b"
COL = {"rest": "#e6e6e6", "cue": "#f7c5c4", "imag": "#3b3b3b", "overt": "#f6e3a6", "other": "#d6ddf0"}
# windows relative to imagined-speech onset (s): (start, end, kind, label)
ROWS = [
    ("MEG picture naming", [(-4.5, -4.0, "rest", ""), (-4.0, -2.0, "cue", "picture"),
                            (-2.0, 0.0, "other", "action"), (0.0, 2.0, "imag", "silent"),
                            (2.0, 4.0, "overt", "overt")]),
    ("FEIS EEG", [(-6.0, -1.0, "cue", "stimulus (heard)"), (-1.0, 0.0, "other", ""),
                  (0.0, 5.0, "imag", "imagined"), (5.0, 10.0, "overt", "spoken"), (10.0, 15.0, "rest", "rest")]),
    ("KaraOne EEG", [(-7.0, -2.0, "rest", "rest"), (-2.0, 0.0, "cue", "prompt"),
                     (0.0, 5.0, "imag", "imagined"), (5.05, 7.05, "overt", "spoken")]),
    ("Chisco EEG", [(-6.0, -5.0, "rest", ""), (-5.0, 0.0, "cue", "sentence (read)"),
                    (0.0, 3.3, "imag", "imagined"), (3.3, 5.1, "rest", "rest")]),
]


def main(out):
    figstyle.update({"font.size": 9, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for r, (name, wins) in enumerate(ROWS):
        y = len(ROWS) - 1 - r
        ax.text(-7.4, y, name, ha="right", va="center", color=INK, fontsize=9)
        for s, e, k, lab in wins:
            ax.add_patch(FancyBboxPatch((s + 0.03, y - 0.3), e - s - 0.06, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                        facecolor=COL[k], edgecolor="none"))
            if lab:
                txt = "#ffffff" if k == "imag" else INK
                ax.text((s + e) / 2, y, lab, ha="center", va="center", color=txt, fontsize=8, clip_on=True)
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(-7.5, 15.2)
    ax.set_ylim(-0.5, len(ROWS) - 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Time from onset of imagined speech (s)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    keys = [("rest", "rest / pre-cue (C1: must be at chance)"), ("cue", "cue or prompt (control; C2 source)"),
            ("imag", "imagined speech (decoded; C3: EOG channels)"), ("overt", "overt speech (control; C4 source)"),
            ("other", "preparation (not decoded)")]
    fig.legend(handles=[Patch(facecolor=COL[k], label=l) for k, l in keys], loc="lower center", ncol=2,
               frameon=False, fontsize=8, bbox_to_anchor=(0.58, 0.0))
    fig.subplots_adjust(left=0.2, right=0.99, top=0.97, bottom=0.33)
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
