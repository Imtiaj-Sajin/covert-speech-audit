"""Group statistics and the LaTeX table for internal and external validation, from the result CSVs.

Internal (MEG silent naming, leave-one-block-out): linear probes of block and position in the
embedding, unconditional carryover penalty, nested loss-weight selection, released final models.
External: Nieto inner-speech EEG (leave-one-session-out, chance 25%) and MegNIST imagined digits
(one participant, leave-one-day-out, chance 10%).

Per participant, accuracy is averaged over seeds. Group tests (n >= 5 participants): one-sided
Wilcoxon signed-rank against chance, TOST within +-3 points of chance, JZS Bayes factor BF01.
Per-participant permutation p-values exist only for the classical decoders (nieto.csv,
ext_megnist_lda.csv); the deep-model rows count participants by seed-averaged accuracy alone.

    python code/stats_validation.py results archive/paper_final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from stats import DELTA, bf01_jzs, tost

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])

# (group, label, file, chance)
DEEP = [
    ("MEG silent naming", "EEGNet encoder, final", "final_plain.csv", 1 / 6),
    ("MEG silent naming", "Full model, final", "final_full.csv", 1 / 6),
    ("MEG silent naming", "Unconditional carryover penalty", "val_carry_uncond.csv", 1 / 6),
    ("MEG silent naming", "Full model, nested weight", "val_full_nested.csv", 1 / 6),
    ("Nieto EEG, inner speech, EEGNet", "EEGNet encoder", "ext_nieto_plain.csv", 0.25),
    ("Nieto EEG, inner speech, EEGNet", "+ articulation projection", "ext_nieto_artic.csv", 0.25),
    ("Nieto EEG, inner speech, EEGNet", "+ session/time adversaries", "ext_nieto_adv.csv", 0.25),
    ("Nieto EEG, inner speech, EEGNet", "+ carryover penalty", "ext_nieto_carry.csv", 0.25),
    ("Nieto EEG, inner speech, EEGNet", "Full model", "ext_nieto_full.csv", 0.25),
    ("MegNIST, EEGNet", "EEGNet encoder", "ext_megnist_plain.csv", 0.1),
    ("MegNIST, EEGNet", "+ day/time adversaries", "ext_megnist_adv.csv", 0.1),
]
NIETO_LDA = [
    ("Nieto EEG, LDA", "Pronounced", "pronounced"),
    ("Nieto EEG, LDA", "Inner", "inner"),
    ("Nieto EEG, LDA", "Visualised", "visualised"),
    ("Nieto EEG, LDA", "C1: inner, pre-cue", "C1 inner, pre-cue"),
    ("Nieto EEG, LDA", "C2: cue $\\rightarrow$ inner, early", "C2 inner, cue -> action_early"),
    ("Nieto EEG, LDA", "C2: cue $\\rightarrow$ inner, late", "C2 inner, cue -> action_late"),
    ("Nieto EEG, LDA", "C4: pronounced $\\rightarrow$ inner", "C4 pronounced -> inner"),
    ("Nieto EEG, LDA", "C4: inner, EXG only", "C4 inner, EXG only"),
    ("Nieto EEG, LDA", "C4: pronounced, EXG only", "C4 pronounced, EXG only"),
]


def summarise(group, label, acc, chance, seeds, n_sig=None):
    acc = np.asarray(acc, float)
    row = dict(group=group, method=label, n=len(acc), seeds=seeds, chance=100 * chance,
               mean=100 * acc.mean(), min=100 * acc.min(), max=100 * acc.max(), n_sig=n_sig,
               p_chance=np.nan, p_equiv=np.nan, bf01=np.nan)
    if len(acc) >= 5:
        d = 100 * (acc - chance)
        row.update(p_chance=wilcoxon(d, alternative="greater").pvalue,
                   p_equiv=tost(d, DELTA), bf01=bf01_jzs(d))
    return row


rows, probes = [], []
for group, label, f, chance in DEEP:
    d = pd.read_csv(R / f)
    acc = d.groupby("participant").balanced_acc.mean()
    rows.append(summarise(group, label, acc, chance, d.seed.nunique()))
for f, label in [("val_probe_plain.csv", "MEG, EEGNet encoder"),
                 ("val_probe_adv.csv", "MEG, + run/time adversaries"),
                 ("val_full_nested.csv", "MEG, full model, nested"),
                 ("ext_nieto_plain.csv", "Nieto, EEGNet encoder"),
                 ("ext_nieto_adv.csv", "Nieto, + adversaries"),
                 ("ext_megnist_plain.csv", "MegNIST, EEGNet encoder"),
                 ("ext_megnist_adv.csv", "MegNIST, + adversaries"),
                 ("mc_sil_plain.csv", "MEG, MEGConformer"),
                 ("mc_sil_adv.csv", "MEG, MEGConformer + adversaries"),
                 ("ext_nieto_mc_plain.csv", "Nieto, MEGConformer"),
                 ("ext_megnist_mc_plain.csv", "MegNIST, MEGConformer")]:
    if not (R / f).exists():
        continue
    d = pd.read_csv(R / f)
    probes.append(dict(model=label, object_acc=100 * d.balanced_acc.mean(),
                       probe_run=100 * d.probe_run.mean(), chance_run=100 * d.chance_run.mean(),
                       probe_tau=100 * d.probe_tau.mean(), chance_tau=100 * d.chance_tau.mean(),
                       lam_selected=d["lam_selected"].mean() if "lam_selected" in d else np.nan))

nieto = pd.read_csv(R / "nieto.csv")
for group, label, key in NIETO_LDA:
    d = nieto[nieto.analysis == key]
    rows.append(summarise(group, label, d.balanced_acc, 0.25, 1, int((d.p < 0.05).sum())))
m = pd.read_csv(R / "ext_megnist_lda.csv")
rows.append(summarise("MegNIST, LDA", "Imagined digits, 0--0.95 s", m.balanced_acc, 0.1, 1, int((m.p < 0.05).sum())))
MEGNIST_P = {"Imagined digits, 0--0.95 s": m.p.iloc[0]}
if (R / "ext_megnist_rest.csv").exists():  # windows re-cut from the continuous recordings
    rest = pd.read_csv(R / "ext_megnist_rest.csv")
    for key, label in [("precue", "C1: pre-cue, $-0.4$--0 s"), ("cue", "Cue, 0.1--0.5 s"),
                       ("late_rest", "Late rest, 1.1--1.5 s"), ("cue -> late_rest", "C2: cue $\\rightarrow$ late rest")]:
        r = rest[rest.analysis == key]
        rows.append(summarise("MegNIST, LDA", label, r.balanced_acc, 0.1, 1, int((r.p < 0.05).sum())))
        MEGNIST_P[label] = r.p.iloc[0]

ORDER = ["MEG silent naming", "Nieto EEG, LDA", "Nieto EEG, inner speech, EEGNet", "MegNIST, LDA",
         "MegNIST, EEGNet"]
df = pd.DataFrame(rows)
df["group"] = pd.Categorical(df.group, ORDER, ordered=True)
df = df.sort_values("group", kind="stable")
df.to_csv(R / "stats_validation.csv", index=False)
pr = pd.DataFrame(probes)
pr.to_csv(R / "stats_probes.csv", index=False)
print(df.round(3).to_string(index=False))
print(pr.round(1).to_string(index=False))


def fmt_p(p):
    return "--" if np.isnan(p) else ("$<$.001" if p < 0.001 else f"{p:.3f}")


with open(OUT / "table_validation.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
             "Decoder & Chance & Mean & Range & $p$ & $p_\\mathrm{equiv}$ \\\\\n")
    for group, g in df.groupby("group", sort=False, observed=True):
        fh.write(f"\\midrule\n\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{group}}} ($n={g.n.iloc[0]}$)}} \\\\\n")
        for r in g.itertuples():
            sup = f"$^{{{r.seeds}}}$" if r.seeds > 1 else ""
            rng = f"{r.min:.1f}--{r.max:.1f}" if r.n > 1 else "--"
            p = fmt_p(r.p_chance) if r.n > 1 else (fmt_p(MEGNIST_P[r.method]) if r.method in MEGNIST_P else "--")
            fh.write(f"{r.method}{sup} & {r.chance:.1f} & {r.mean:.1f} & {rng} & {p} & {fmt_p(r.p_equiv)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(OUT / "table_probes.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
             "Model & Object & Block probe & Position probe \\\\\n\\midrule\n")
    for r in pr.itertuples():
        fh.write(f"{r.model} & {r.object_acc:.1f} & {r.probe_run:.1f} ({r.chance_run:.1f}) & "
                 f"{r.probe_tau:.1f} ({r.chance_tau:.1f}) \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")


# EEG-derived (EEGNet) against MEG-native (MEGConformer) backbone, same protocol and seeds
BACKBONE = [
    ("Picture (control)", "dec_picture.csv", "mc_picture.csv", 1 / 6),
    ("Overt naming (control)", "dec_overt.csv", "mc_overt.csv", 1 / 6),
    ("Silent, plain", "dec_sil_plain.csv", "mc_sil_plain.csv", 1 / 6),
    ("Silent, + articulation", "dec_sil_artic.csv", "mc_sil_artic.csv", 1 / 6),
    ("Silent, + adversaries", "dec_sil_adv.csv", "mc_sil_adv.csv", 1 / 6),
    ("Silent, + carryover", "dec_sil_carry.csv", "mc_sil_carry.csv", 1 / 6),
    ("Silent, full model", "dec_sil_full.csv", "mc_sil_full.csv", 1 / 6),
    ("Nieto inner, plain", "ext_nieto_plain.csv", "ext_nieto_mc_plain.csv", 0.25),
    ("Nieto inner, full", "ext_nieto_full.csv", "ext_nieto_mc_full.csv", 0.25),
    ("MegNIST, plain", "ext_megnist_plain.csv", "ext_megnist_mc_plain.csv", 0.1),
]
brows = []
for label, fe, fm, ch in BACKBONE:
    if not (R / fm).exists():
        continue
    e = pd.read_csv(R / fe).groupby("participant").balanced_acc.mean()
    m = pd.read_csv(R / fm).groupby("participant").balanced_acc.mean()
    r = summarise("backbone", label, m, ch, pd.read_csv(R / fm).seed.nunique())
    r.update(eegnet=100 * e.mean())
    brows.append(r)
bk = pd.DataFrame(brows)
bk.to_csv(R / "stats_backbone.csv", index=False)
print(bk[["method", "eegnet", "mean", "min", "max", "p_chance", "p_equiv", "bf01"]].round(3).to_string(index=False))
with open(OUT / "table_backbone.tex", "w", newline="\n") as fh:
    fh.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
             "Task & Ch. & EEGNet & MEGConf. & Range & $p$ & $p_\\mathrm{equiv}$ \\\\\n\\midrule\n")
    for r in bk.itertuples():
        rng = f"{r.min:.1f}--{r.max:.1f}" if r.n > 1 else "--"
        fh.write(f"{r.method} & {r.chance:.1f} & {r.eegnet:.1f} & {r.mean:.1f} & {rng} & "
                 f"{fmt_p(r.p_chance)} & {fmt_p(r.p_equiv)} \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
