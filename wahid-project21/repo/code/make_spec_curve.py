"""Every imagined-speech decoding analysis of the paper, one panel per dataset.

One point per specification (dataset x features x split x variant): group-mean balanced accuracy
relative to chance, (accuracy / chance - 1) x 100, with a 95% t interval over participants, grouped by
split type (x) and sorted within it. Navy: whole trials or segments held out; yellow: one-second
segments split at random; filled: fixed-effects permutation p < 0.05 (uncorrected), hollow otherwise;
circles: time-locked features, triangles: band power. Inputs: results/audit_<set>.csv and _participants.csv (code/audit.py); eye-
channel-only sets are checks, not imagined-speech decoders, and are left out.

    python code/make_spec_curve.py paper_jne/fig_spec_curve.pdf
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
HELD, LEAK, NS = figstyle.NAVY, figstyle.YELLOW, figstyle.GREY
DATASETS = [("meg", "MEG"), ("feis", "FEIS"), ("karaone", "KaraOne"), ("chisco", "Chisco")]
SPLITS = [("imagined", "whole trials held out"), ("segments, block", "segments held out"),
          ("segments, random", "segments split at random")]
VARIANTS = [("eogfree", "EOG regressed out"), ("causal", "causal filter"), ("phonemes", "one section"),
            ("words", "one section")]


def specs():
    rows = []
    for f in sorted(R.glob("audit_*_participants.csv")):
        name = f.stem.replace("audit_", "").replace("_participants", "")
        parts = name.split("_")
        ds, feat = parts[0], parts[-1]
        variant = parts[1:-1]
        if ds not in dict(DATASETS) or "eog" in variant:
            continue
        p = pd.read_csv(f)
        g = pd.read_csv(R / f"audit_{name}.csv").set_index("analysis")
        chance = g.chance.iloc[0] / 100
        for an, _ in SPLITS:
            if an not in set(p.analysis):
                continue
            rel = (p[p.analysis == an].acc.to_numpy() / chance - 1) * 100
            h = tdist.ppf(0.975, len(rel) - 1) * rel.std(ddof=1) / np.sqrt(len(rel))
            rows.append(dict(dataset=ds, features=feat, split=an, variant=set(variant), mean=rel.mean(),
                             lo=rel.mean() - h, hi=rel.mean() + h, p=g.loc[an, "p_perm"]))
    return pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)


def main(out):
    figstyle.update({"font.size": 9})
    d = specs()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey=False)
    for ax, (ds, title) in zip(axes.ravel(), DATASETS):
        sub = d[d.dataset == ds]
        for k, (an, lab) in enumerate(SPLITS):
            g = sub[sub.split == an].sort_values("mean")
            xs = k + np.linspace(-0.38, 0.38, len(g)) if len(g) > 1 else np.array([float(k)])
            col = LEAK if an == "segments, random" else HELD
            for x, (_, r) in zip(xs, g.iterrows()):
                mk = "o" if r.features == "evoked" else "^"
                ax.plot([x, x], [r.lo, r.hi], color=col, lw=1.0, zorder=2)
                ax.plot(x, r["mean"], marker=mk, ms=5, color=col, mfc=col if r.p < 0.05 else "white", mew=1.2, zorder=3)
        ax.axhline(0, **figstyle.CHANCE, zorder=1)
        ax.set_xticks(range(len(SPLITS)), ["whole trials\nheld out", "segments\nheld out", "segments\nat random"],
                      fontsize=8.5)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.set_xlim(-0.55, len(SPLITS) - 0.45)
        ax.set_xlabel(f"{title} ({sub.shape[0]} analyses)", fontsize=8.5)
    for a in axes[:, 0]:
        a.set_ylabel("accuracy above chance (% of chance)")
    h = [plt.Line2D([], [], color=HELD, marker="o", ms=5, mfc="white", mew=1.2, lw=1.0, label="held out"),
         plt.Line2D([], [], color=LEAK, marker="o", ms=5, mfc="white", mew=1.2, lw=1.0, label="split at random"),
         plt.Line2D([], [], color=INK, marker="o", ms=5, mfc=INK, ls="", label="$p<0.05$"),
         plt.Line2D([], [], color=INK, marker="o", ms=5, mfc="white", mew=1.2, ls="", label="$p\\geq0.05$"),
         plt.Line2D([], [], color=MUTED, marker="o", ms=5, mfc="white", mew=1.2, ls="", label="time-locked"),
         plt.Line2D([], [], color=MUTED, marker="^", ms=5, mfc="white", mew=1.2, ls="", label="band power")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=True, fontsize=8, bbox_to_anchor=(0.53, 1.0),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.0, h_pad=1.0)
    figstyle.save(fig, out)
    held = d[d.split != "segments, random"]
    print("saved", out, len(d), "specifications;", (d.split == "segments, random").sum(), "random-split;",
          "held-out CIs including chance:", int(((held.lo <= 0) & (held.hi >= 0)).sum()), "of", len(held))


if __name__ == "__main__":
    main(sys.argv[1])
