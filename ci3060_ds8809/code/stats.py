"""Submission-grade statistics for every decoder and every check, from saved per-trial predictions.

Permutations. For each participant one set of 10,000 label permutations is drawn within blocks and
reused for every decoder, check, and analysis (seed fixed per participant), so that one set of
predictions always gets one p-value, and the nulls of different decoders are aligned for max-T
correction. Objects rarely repeat on consecutive trials (2.4%, 16.7% expected), and the previous
object is partly decodable, so a free shuffle within blocks would ignore the design; permutations
are therefore restricted to orders with no more immediate repeats than the observed block
(--free: unrestricted shuffles, for comparison).

Per participant: balanced accuracy averaged over seeds and its permutation p (the same permutation
applied to every seed). Group level, two estimands:
  fixed effects   mean accuracy against the mean of the participants' nulls (p_group_perm); tests
                  the global null that every participant is at chance
  random effects  one-sided t-test of (accuracy - null mean) over participants (p_random) and
                  one-sided Wilcoxon against chance (p_chance); the population mean
Families (corrected separately, single-step max-T over the aligned group nulls, Holm for comparison):
  confirmatory  the decoders of the analysis plan (base SVM, broadband tangent space, EEGNet encoder
                with each component and the full model) and the MEG-native backbone that the
                29 October amendment named as primary
  secondary     decoders added before the silent-naming results were known, and the two tangent
                variants chosen from an exploratory screen
  exploratory   the latency-tolerant decoder, added after the main results
95% t-interval over participants, TOST against +-3 points (and the smallest bound at which TOST
holds), JZS Bayes factor. --exclude drops participants. --checks writes the same statistics for the
check predictions of code/latency_checks.py.

    python code/stats.py derivatives/epochs results --out results/stats_silent.csv
    python code/stats.py derivatives/epochs results --checks results/preds --out results/stats_checks.csv
"""
import argparse
import re
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.stats import t as tdist, ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

import folds

N_PERM, SEED = 10000, 0
CHANCE = 1 / 6
DELTA = 3.0  # equivalence bound, percentage points around chance

# display name -> (family, list of glob patterns for prediction files; {sub} = participant stem)
METHODS = {
    "Base SVM (reproduced)": ("confirmatory", ["preds/svm_silent_{sub}.npy"]),
    "Tangent space": ("confirmatory", ["preds/tangent_silent_{sub}.npy"]),
    "EEGNet encoder": ("confirmatory", ["dec_sil_plain_{sub}_seed*_pred.npy"]),
    "+ articulation projection": ("confirmatory", ["dec_sil_artic_{sub}_seed*_pred.npy"]),
    "+ run/time adversaries": ("confirmatory", ["dec_sil_adv_{sub}_seed*_pred.npy"]),
    "+ carryover penalty": ("confirmatory", ["dec_sil_carry_{sub}_seed*_pred.npy"]),
    "Full model": ("confirmatory", ["dec_sil_full_{sub}_seed*_pred.npy"]),
    "MEGConformer encoder": ("confirmatory", ["mc_sil_plain_{sub}_seed*_pred.npy"]),
    "MEGConformer + articulation": ("confirmatory", ["mc_sil_artic_{sub}_seed*_pred.npy"]),
    "MEGConformer + adversaries": ("confirmatory", ["mc_sil_adv_{sub}_seed*_pred.npy"]),
    "MEGConformer + carryover": ("confirmatory", ["mc_sil_carry_{sub}_seed*_pred.npy"]),
    "MEGConformer full model": ("confirmatory", ["mc_sil_full_{sub}_seed*_pred.npy"]),
    "Shrinkage LDA": ("secondary", ["preds/lda_silent_{sub}.npy"]),
    "Filter-bank tangent space": ("secondary", ["preds/fb_tangent_silent_{sub}.npy"]),
    "XDAWN tangent space": ("secondary", ["preds/xdawn_silent_{sub}.npy"]),
    "ShallowFBCSPNet": ("secondary", ["m_shallow_{sub}_seed*_pred.npy", "m_shallow_s1-4_{sub}_seed*_pred.npy"]),
    "ATCNet": ("secondary", ["m_atcnet_{sub}_seed*_pred.npy", "m_atcnet_s1-4_{sub}_seed*_pred.npy"]),
    "Deep4Net": ("secondary", ["m_deep4_{sub}_seed*_pred.npy", "m_deep4_s1-4_{sub}_seed*_pred.npy"]),
    "EEGConformer": ("secondary", ["m_conformer_{sub}_seed*_pred.npy", "m_conformer_s1-4_{sub}_seed*_pred.npy"]),
    "Brainmagick (pooled)": ("secondary", ["preds/bm_silent_{sub}_seed*.npy"]),
    "Multi-step training, all steps": ("secondary", ["m_multistep_all_{sub}_seed*_pred.npy",
                                                     "m_multistep_all_s1-4_{sub}_seed*_pred.npy"]),
    "Multi-step training, + overt": ("secondary", ["m_multistep_overt_{sub}_seed*_pred.npy",
                                                   "m_multistep_overt_s1-4_{sub}_seed*_pred.npy"]),
    "Multi-step training, + picture": ("secondary", ["m_multistep_picture_{sub}_seed*_pred.npy",
                                                     "m_multistep_picture_s1-4_{sub}_seed*_pred.npy"]),
    # the other feature sets of the exploratory screen on silent naming (code/explore_silent.py,
    # code/explore_pooled.py) from which the filter-bank and XDAWN variants were chosen; counted in
    # the secondary family so that the selection is corrected for
    "Screen: evoked, 2 s": ("secondary", ["preds/evoked_silent_{sub}.npy"]),
    "Screen: evoked, 1 s": ("secondary", ["preds/evoked_1s_silent_{sub}.npy"]),
    "Screen: band power": ("secondary", ["preds/bandpower_silent_{sub}.npy"]),
    "Screen: pseudo-trials": ("secondary", ["preds/pseudo_silent_{sub}.npy"]),
    "Screen: pooled filter bank": ("secondary", ["preds/pooled_fb_silent_{sub}.npy"]),
    # exploratory, added after the main results (code/latency_decoder.py, code/latency_checks.py)
    "Latency-tolerant LDA": ("exploratory", ["preds/checks_latency_silent_{sub}.npy"]),
}
REFERENCE = "Base SVM (reproduced)"


def to_index(p, offset, name):
    """Class indices 0-5 from saved predictions (-1: rejected trial). Classical scripts save object
    codes (offset to offset+5), deep models save indices; refuse files that fit both."""
    valid = p[p >= 0]
    if valid.max() > 5:
        return np.where(p >= 0, p - offset, -1)
    if valid.min() < offset:
        return p
    raise ValueError(f"{name}: cannot tell object codes from class indices")


def balanced_acc(Y, pred, n_classes=6):
    """Balanced accuracy for each row of label matrix Y (P x n) against fixed predictions."""
    rec = [((Y == c) & (pred == c)).sum(1) / np.maximum((Y == c).sum(1), 1) for c in range(n_classes)]
    return np.mean(rec, axis=0)


def tost(x, delta):
    """Two one-sided t-tests: is the mean of x within (-delta, +delta)? Returns the larger p."""
    n, m, se = len(x), np.mean(x), np.std(x, ddof=1) / np.sqrt(len(x))
    p_low = 1 - tdist.cdf((m + delta) / se, n - 1)
    p_high = tdist.cdf((m - delta) / se, n - 1)
    return max(p_low, p_high)


def bf01_jzs(x, r=np.sqrt(2) / 2):
    """Bayes factor for H0 (mean 0) over H1 (Cauchy prior with scale r), one-sample t-test
    (Rouder et al., 2009)."""
    n = len(x)
    t = np.mean(x) / (np.std(x, ddof=1) / np.sqrt(n))
    v = n - 1
    null = (1 + t ** 2 / v) ** (-(v + 1) / 2)
    f = lambda g: ((1 + n * g * r ** 2) ** -0.5 * (1 + t ** 2 / ((1 + n * g * r ** 2) * v)) ** (-(v + 1) / 2)
                   * (2 * np.pi) ** -0.5 * g ** -1.5 * np.exp(-1 / (2 * g)))
    alt = integrate.quad(f, 0, np.inf)[0]
    return null / alt


def repeats(Z):
    return (Z[..., 1:] == Z[..., :-1]).sum(-1)


def permuted_labels(y, block, seed, n=N_PERM, free=False):
    """n permutations of y within blocks; unless free, only orders with no more immediate repeats
    than the observed block (rejection sampling). Deterministic for a given seed."""
    rng = np.random.RandomState(seed)
    Y = np.tile(y, (n, 1))
    for b in np.unique(block):
        idx = np.flatnonzero(block == b)
        yb, kept, need = y[idx], [], n
        limit = repeats(yb) if not free else len(idx)
        while need > 0:
            Z = yb[rng.rand(max(4 * need, 2000), len(idx)).argsort(1)]
            Z = Z[repeats(Z) <= limit][:need]
            kept.append(Z)
            need -= len(Z)
        Y[:, idx] = np.concatenate(kept)
    return Y


class Participants:
    """Labels, blocks and cached permutations of every participant."""

    def __init__(self, epochs, exclude=(), free=False):
        self.data = {}
        for p in sorted(epochs.glob("sub-*.npz")):
            if p.stem.replace("sub-", "") in exclude:
                continue
            d = folds.load(p)
            y = d["y"] - d["y"].min()
            seed = SEED + int(p.stem.replace("sub-", ""))
            self.data[p.stem] = dict(y=y, offset=d["y"].min(), block=d["block"],
                                     Y=permuted_labels(y, d["block"], seed, free=free))

    def test(self, files_by_sub):
        """Per-participant accuracy, null and p for one decoder; None if any participant is missing."""
        out = {}
        for sub, d in self.data.items():
            files = files_by_sub.get(sub, [])
            if not files:
                return None
            raw = [np.load(f) for f in files]
            if not any((p >= 0).any() for p in raw):  # e.g. a condition that does not apply to this participant
                continue
            preds = [to_index(p, d["offset"], f) for p, f in zip(raw, files)]
            ok = np.all([p >= 0 for p in preds], axis=0)
            y, Y = d["y"][ok], d["Y"][:, ok]
            acc = np.mean([balanced_acc(y[None], p[ok])[0] for p in preds])
            null = np.mean([balanced_acc(Y, p[ok]) for p in preds], axis=0)
            out[sub] = dict(acc=acc, null=null, p=(1 + np.sum(null >= acc)) / (1 + N_PERM), seeds=len(files))
        return out


def summarise(name, res):
    accs = np.array([r["acc"] for r in res.values()])
    nulls = np.array([r["null"] for r in res.values()])
    gnull = nulls.mean(0)
    n, se = len(accs), accs.std(ddof=1) / np.sqrt(len(accs))
    p_perm = (1 + np.sum(gnull >= accs.mean())) / (1 + N_PERM)
    return dict(method=name, mean=100 * accs.mean(),
                ci_t_lo=100 * (accs.mean() - tdist.ppf(0.975, n - 1) * se),
                ci_t_hi=100 * (accs.mean() + tdist.ppf(0.975, n - 1) * se),
                min=100 * accs.min(), max=100 * accs.max(),
                n_sig=int(sum(r["p"] < 0.05 for r in res.values())),
                p_group_perm=p_perm, p_group_perm_mcse=np.sqrt(p_perm * (1 - p_perm) / N_PERM),
                p_random=ttest_1samp(accs - nulls.mean(1), 0, alternative="greater").pvalue,
                p_chance=wilcoxon(accs - CHANCE, alternative="greater").pvalue,
                equiv_bound=100 * (abs(accs.mean() - CHANCE) + tdist.ppf(0.95, n - 1) * se),
                p_equiv=tost(100 * accs - 100 * CHANCE, DELTA),
                bf01=bf01_jzs(100 * accs - 100 * CHANCE),
                seeds=int(min(r["seeds"] for r in res.values())), n=n), accs, gnull


def max_t(stats_, gnulls):
    """Single-step max-T adjusted p over decoders whose group nulls share permutations."""
    obs = np.array([s["mean"] / 100 for s in stats_])
    mx = np.max(np.stack(gnulls), axis=0)
    return [(1 + np.sum(mx >= o)) / (1 + N_PERM) for o in obs]


def run_methods(P, results):
    rows, gnulls, per_sub = [], {}, {}
    for name, (family, patterns) in METHODS.items():
        files = {sub: sorted({f for pat in patterns for f in glob(str(results / pat.format(sub=sub)))})
                 for sub in P.data}
        res = P.test(files)
        if res is None:
            print(f"skipping {name}: predictions missing")
            continue
        row, accs, gnull = summarise(name, res)
        row["family"] = family
        rows.append(row); gnulls[name] = gnull; per_sub[name] = res
        print(f"{name:32s} {row['mean']:5.1f}  p_perm {row['p_group_perm']:.4f}  sig {row['n_sig']}/{len(accs)}",
              flush=True)
    df = pd.DataFrame(rows)
    df["p_maxT"], df["p_holm"] = np.nan, np.nan
    for fam, g in df.groupby("family"):
        df.loc[g.index, "p_maxT"] = max_t(g.to_dict("records"), [gnulls[m] for m in g.method])
        df.loc[g.index, "p_holm"] = multipletests(g.p_group_perm, method="holm")[1]
    ref = np.array([per_sub[REFERENCE][s]["acc"] for s in P.data])
    df["p_vs_base"] = [np.nan if m == REFERENCE else
                       wilcoxon(np.array([per_sub[m][s]["acc"] for s in P.data]), ref).pvalue for m in df.method]
    long = pd.DataFrame([dict(method=m, participant=s, acc=100 * r["acc"], p=r["p"])
                         for m, res in per_sub.items() for s, r in res.items()])
    return df, long


def run_checks(P, pred_dir):
    """Every check prediction set of latency_checks.py: checks_<decoder>_<condition>_sub-<id>.npy."""
    pat = re.compile(r"checks_(lda|latency|fbtangent|tangent)_(.+)_(sub-\d+)\.npy$")
    found = {}
    for f in sorted(pred_dir.glob("checks_*_sub-*.npy")):
        m = pat.search(f.name)
        if m:
            found.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = [str(f)]
    rows = []
    for (dec, cond), files in sorted(found.items()):
        res = P.test(files)
        if res is None:
            continue
        row, _, _ = summarise(f"{dec}:{cond}", res)
        row.update(decoder=dec, condition=cond)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("epochs", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/stats_silent.csv"))
    ap.add_argument("--exclude", nargs="*", default=[], help="participant IDs to leave out")
    ap.add_argument("--checks", type=Path, help="directory of check predictions (latency_checks.py)")
    ap.add_argument("--free", action="store_true", help="unrestricted within-block permutations")
    a = ap.parse_args()
    P = Participants(a.epochs, a.exclude, a.free)
    if a.checks:
        df = run_checks(P, a.checks)
    else:
        df, long = run_methods(P, a.results)
        long.to_csv(a.out.with_name(a.out.stem + "_participants.csv"), index=False)
    df.to_csv(a.out, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
