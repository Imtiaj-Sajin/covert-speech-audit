"""Single-electrode decoding maps (results/searchlight_*_group.csv from code/searchlight.py).

Rows: datasets. Columns: the positive control(s) of the dataset and the imagined-speech window
(time-locked and band power). Colour: group-mean balanced accuracy minus chance (percentage points),
diverging around chance, one symmetric scale per dataset so that its control and imagined maps are
comparable. Ringed electrodes: Wilcoxon across participants, Benjamini-Hochberg FDR < 0.05.
Sensor positions: MEG from the raw recordings, EEG from the standard 10-05 layout (KaraOne, FEIS, Chisco); KaraOne CB1/CB2, and in Chisco the six unlabelled channels and seven
extended sites outside the 10-05 layout (P11/12, PO11/12, POO11h/12h, TPP5h), have no standard position and
are omitted.

    python code/make_searchlight_figure.py paper_jne/fig_searchlight.pdf
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
import figstyle

mne.set_log_level("ERROR")
R = Path("results")
INK, MUTED = "#1f1f1f", "#6b6b6b"
# diverging teal (below chance) - white (chance) - violet (above chance)
CMAP = LinearSegmentedColormap.from_list("teal_violet", ["#0f7c86", "#7fc7c9", "#f7f7f7", "#b79ad8", "#5b2a9e"])
ROWS = [  # dataset, title, [(window, column title)], channel-name source
    ("meg", "MEG picture naming", [("picture", "picture (evoked)"), ("overt", "overt naming (evoked)"),
                                   ("imagined", "silent naming (evoked)"), ("imagined_power", "silent naming (power)")]),
    ("feis", "FEIS", [("overt", "overt speech (power)"), ("imagined", "imagined (evoked)"),
                      ("imagined_power", "imagined (power)")]),
    ("karaone", "KaraOne", [("prompt", "prompt (evoked)"), ("overt", "overt speech (evoked)"),
                            ("imagined", "imagined (evoked)"), ("imagined_power", "imagined (power)")]),
    ("chisco", "Chisco", [("reading_length", "sentence length, reading"), ("imagined", "imagined (evoked)"),
                          ("imagined_power", "imagined (power)")]),
]


def meg_pos():
    raw = mne.io.read_raw_fif(sorted(Path("data/zenodo_15789569/raw/1002").glob("*.fif"))[0]).pick("meg")
    names = list(np.load("derivatives/epochs/sub-1002.npz")["ch_names"])
    xyz = np.array([raw.info["chs"][raw.ch_names.index(n)]["loc"][:3] for n in names])
    xyz = xyz - xyz.mean(0)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    theta, phi = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
    xy = np.c_[theta * np.cos(phi), theta * np.sin(phi)]
    return (xy - xy.mean(0)) / np.abs(xy).max() * 0.085, np.ones(len(names), bool), None


def eeg_info(names, montage):
    """2D electrode positions on MNE's default head circle (radius 0.095): azimuthal projection about the
    centre of the Fpz-Oz-T7-T8 ring of the full layout, scaled so that this ring lies on the circle (the
    EEGLAB convention), whichever electrodes a dataset has."""
    m = mne.channels.make_standard_montage(montage)
    p = m.get_positions()["ch_pos"]
    ring = [k for k in ("Fpz", "Oz", "T7", "T8") if k in p] or ["C17", "A23", "D23", "B26"]
    c = np.array([(p[ring[2]][0] + p[ring[3]][0]) / 2, (p[ring[0]][1] + p[ring[1]][1]) / 2,
                  np.mean([p[k][2] for k in ring])])
    low = {n.lower(): n for n in m.ch_names}
    keep = np.array([n.lower() in low for n in names])
    xyz = np.array([p[low[n.lower()]] for n in np.asarray(names)[keep]]) - c
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    theta, phi = np.arccos(np.clip(xyz[:, 2], -1, 1)), np.arctan2(xyz[:, 1], xyz[:, 0])
    return np.c_[np.cos(phi), np.sin(phi)] * (theta / (np.pi / 2) * 0.095)[:, None], keep, None


def positions(ds):
    if ds == "meg":
        return meg_pos()
    f = {"feis": "derivatives/feis/sub-01.npz", "karaone": "G:/ci_data/karaone_deriv/karaone/sub-MM05.npz",
         "chisco": "G:/ci_data/chisco_deriv/chisco/sub-01.npz"}[ds]
    return eeg_info(list(np.load(f)["ch_names"]), "standard_1005")


def main(out):
    figstyle.update({"font.size": 8.5, "font.family": "serif"})
    ncol = max(len(r[2]) for r in ROWS)
    fig, axes = plt.subplots(len(ROWS), ncol + 1, figsize=(7.16, 1.75 * len(ROWS)),
                             gridspec_kw=dict(width_ratios=[1] * ncol + [0.07], wspace=0.15, hspace=0.45))
    for r, (ds, title, cols) in enumerate(ROWS):
        g = pd.read_csv(R / f"searchlight_{ds}_group.csv")
        pos, keep, sphere = positions(ds)
        maps = {w: g[g.window == w].sort_values("channel") for w, _ in cols}
        vmax = max(np.abs((m["mean"] - m.chance).to_numpy()[keep]).max() for m in maps.values())
        vmax = np.ceil(vmax * 2) / 2
        for c in range(ncol):
            ax = axes[r, c]
            if c >= len(cols):
                ax.axis("off")
                continue
            w, lab = cols[c]
            m = maps[w]
            val = (m["mean"] - m.chance).to_numpy()[keep]
            sig = (m.p_fdr < 0.05).to_numpy()[keep]
            im, _ = mne.viz.plot_topomap(val, pos, axes=ax, show=False, cmap=CMAP, vlim=(-vmax, vmax),
                                         contours=0, sensors=False, mask=sig, extrapolate="head" if ds != "meg" else "box", sphere=sphere,
                                         mask_params=dict(marker="o", markerfacecolor="white",
                                                          markeredgecolor=INK, markersize=3.5, linewidth=0))
            ax.set_title(lab, fontsize=8, color=INK, pad=2)
        axes[r, 0].text(-0.32, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="center",
                        va="center", fontsize=9, fontweight="bold", color=INK)
        cb = fig.colorbar(im, cax=axes[r, -1], ticks=[-vmax, 0, vmax])
        cb.ax.set_yticklabels([f"{-vmax:g}", "0", f"+{vmax:g}"], fontsize=7.5)
        cb.outline.set_visible(False)
        if r == 0:
            cb.set_label("points above chance", fontsize=7.5)
    figstyle.save(fig, out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
