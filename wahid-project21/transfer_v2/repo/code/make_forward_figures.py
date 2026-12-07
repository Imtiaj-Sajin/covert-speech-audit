"""Figures of the forward-model paper (paper_forward/).

Fig 1  layer audit on MEG (development blocks 1-8): accuracy after each pipeline stage, and accuracy of
       200 ms slices across the picture, silent and overt steps.
Fig 2  FROZEN_V5 against the best other decoder on every task (participants as points).
Fig 3  silent naming: every test of the forward model is at chance, with the picture-step positive control.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "forward"
OUT = ROOT / "paper_forward"
OUT.mkdir(exist_ok=True)
W2 = 7.2


def sem(x):
    return np.std(x, ddof=1) / np.sqrt(len(x))


def fig1():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.5]))
    stages = ["s0_raw_200Hz", "s1_detrend", "s2_decimate_50Hz", "s3_whiten", "s4_project_k16"]
    labels = ["Raw", "Detrend", "50 Hz", "Whiten", "Project"]
    cols = {"picture": fs.RED, "overt": fs.ORANGE, "silent": fs.NAVY}
    names = {"picture": "Picture", "overt": "Overt naming", "silent": "Silent naming"}
    ax = axs[0]
    for w, c in cols.items():
        d = pd.read_csv(R / f"layer_audit_{w}.csv")
        m = [100 * d[d.stage == s].acc.mean() for s in stages]
        e = [100 * sem(d[d.stage == s].acc) for s in stages]
        ax.errorbar(range(len(stages)), m, yerr=e, color=c, marker="o", mfc="white", ms=4, lw=1.2, capsize=2, label=names[w])
    ax.axhline(100 / 6, **fs.CHANCE)
    ax.set_xticks(range(len(stages)), labels, rotation=30)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("a  Information after each layer", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[1]
    for w, c in cols.items():
        d = pd.read_csv(R / f"layer_audit_{w}.csv")
        d = d[d.stage.str.startswith("s5_win_")]
        d = d.assign(t=d.stage.str.slice(7).str.split("-").str[0].astype(float))
        t0 = d.t.min()
        g = d.groupby("t").acc
        x = g.mean().index - t0 + 0.1
        ax.errorbar(x, 100 * g.mean(), yerr=100 * g.apply(sem), color=c, marker="o", mfc="white", ms=3.5, lw=1.2, capsize=2)
    ax.axhline(100 / 6, **fs.CHANCE)
    ax.set_xlabel("Time from step onset (s, 200 ms slices)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("b  Information across the step", loc="left", fontsize=9)
    fig.tight_layout()
    fs.save(fig, OUT / "fig1_layer_audit.pdf", bbox_inches="tight")
    fs.save(fig, OUT / "fig1_layer_audit.png", dpi=200, bbox_inches="tight")


def fig2():
    rk = pd.read_csv(R / "ranking.csv")
    pp = pd.read_csv(R / "ranking_participants.csv")
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    for i, r in enumerate(rk.itertuples()):
        g = pp[pp.task == r.task]
        jit = np.linspace(-0.08, 0.08, len(g))
        ax.scatter(i - 0.17 + jit, 100 * g.best_other, s=8, color=fs.GREY, zorder=2)
        ax.scatter(i + 0.17 + jit, 100 * g.ours, s=8, color=fs.RED, alpha=0.6, zorder=2)
        ax.plot([i - 0.3, -0.04 + i], [r.best_other_acc] * 2, color=fs.INK, lw=1.6)
        ax.plot([i + 0.04, i + 0.3], [r.ours] * 2, color=fs.RED, lw=1.6)
        ax.plot([i - 0.42, i + 0.42], [r.chance] * 2, **fs.CHANCE)
        ax.text(i, 73, f"rank {r.rank}/{r.of}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(rk)), [f"{a}\n{b}" for a, b in zip(rk.dataset, rk.step)], fontsize=6.5)
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_ylim(0, 78)
    ax.scatter([], [], color=fs.RED, s=10, label="Forward model (frozen)")
    ax.scatter([], [], color=fs.GREY, s=10, label="Best other decoder on the task")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    fig.tight_layout()
    fs.save(fig, OUT / "fig2_ranking.pdf", bbox_inches="tight")
    fs.save(fig, OUT / "fig2_ranking.png", dpi=200, bbox_inches="tight")


def fig3():
    v5s = pd.read_csv(R / "v5_meg_silent.csv").bacc
    v5p = pd.read_csv(R / "v5_meg_picture.csv").bacc
    pic = pd.read_csv(R / "reactivation_jit0.1_windows.csv")
    ovc = pd.read_csv(R / "reactivation_overtcode_windows.csv")
    pool = pd.read_csv(R / "pooled_hyperalign.csv")
    ps, pp_ = pool[pool.window == "silent"], pool[pool.window == "picture"]
    items = [("Picture step\n(positive control)", v5p, fs.RED),
             ("Silent naming\nforward model", v5s, fs.NAVY),
             ("Picture code,\nonset marginalised", pic.latent_silent, fs.NAVY),
             ("Overt code,\nonset marginalised", ovc.latent_silent, fs.NAVY),
             ("Pooled over\n7 participants", ps.hyper, fs.NAVY),
             ("Before picture\n(negative control)", pic.latent_pre, fs.GREY)]
    fig, ax = plt.subplots(figsize=(W2, 2.8))
    from scipy.stats import ttest_1samp
    for i, (lab, v, c) in enumerate(items):
        v = 100 * np.asarray(v)
        ax.scatter(i + np.linspace(-0.12, 0.12, len(v)), v, s=10, color=c, alpha=0.7)
        ax.errorbar(i + 0.25, v.mean(), yerr=sem(v), color=c, marker="o", mfc="white", ms=5, capsize=2)
        p = ttest_1samp(v - 100 / 6, 0, alternative="greater").pvalue
        ax.text(i, 62, f"P = {p:.2g}", ha="center", fontsize=6.5)
    ax.axhline(100 / 6, **fs.CHANCE)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=6.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(8, 68)
    fig.tight_layout()
    fs.save(fig, OUT / "fig3_silent.pdf", bbox_inches="tight")
    fs.save(fig, OUT / "fig3_silent.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print("figures written to", OUT)
