"""Efficiency of each transform against a genie detector on synthetic data.

The genie knows the true class spatial patterns, the waveform and the jitter range (time-locked: matched
template; jittered: maximum template response over +-300 ms; power: log variance along each true pattern),
and is scored by the same probe as every transform (code/info_probe.py). It is a strong reference, not the
exact Bayes-optimal observer (no noise whitening), so efficiency can slightly exceed 1.
Efficiency of a transform = its bits / the genie's bits, at the same signal and amplitude.

    python code/efficiency.py results/efficiency.csv --jobs 12
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import info_probe as ip
import info_probe2 as ip2
import math_battery as mb

AMPS = (0.08, 0.15, 0.25)
KINDS = ("locked", "jitter", "power")


def wave(t, t0):
    return np.exp(-((t - t0) / 0.1) ** 2) * np.sin(2 * np.pi * 6 * (t - t0))


def synth(kind, seed, amp, n_obj=6, n_blk=8, per=5, C=20, sf=200.0, dur=2.0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / sf)
    y = np.tile(np.repeat(np.arange(n_obj), per), n_blk)
    block = np.repeat(np.arange(n_blk), n_obj * per)
    mix = rng.standard_normal((C, C)) / np.sqrt(C)
    X = np.einsum("cd,ndt->nct", mix, mb.smooth(rng.standard_normal((len(y), C, t.size)), sf, 0.02))
    X /= X.std()
    pat = rng.standard_normal((n_obj, C))
    for i in range(len(y)):
        if kind == "locked":
            w = wave(t, 1.0)
        elif kind == "jitter":
            w = wave(t, 1.0 + rng.uniform(-0.3, 0.3))
        else:
            w = 0.7 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
        X[i] += amp * np.outer(pat[y[i]], w)
    return X, y, block, sf, pat


def genie(X, y, block, sf, kind, pat):
    t = np.arange(X.shape[-1]) / sf
    if kind == "locked":
        F = np.einsum("nct,kc,t->nk", X, pat, wave(t, 1.0))
    elif kind == "jitter":
        F = np.max([np.einsum("nct,kc,t->nk", X, pat, wave(t, 1.0 + g)) for g in np.arange(-0.3, 0.301, 0.01)], 0)
    else:
        F = np.log(np.einsum("kc,nct->nkt", pat, X).var(-1))
    out = []
    for b in np.unique(block):
        tr, te = block != b, block == b
        out.append((te.sum(), ip.info_bits(F[tr], y[tr], F[te], y[te], block[tr])))
    return float(np.average([v for _, v in out], weights=[w for w, _ in out]))


def run(kind, amp, seed):
    X, y, block, sf, pat = synth(kind, seed, amp)
    r = dict(kind=kind, amp=amp, seed=seed, genie=genie(X, y, block, sf, kind, pat))
    r.update(ip.probe(X, y, block, sf, list(ip.TRANSFORMS)))
    r.update(ip2.probe(X, y, block, sf, [n for n in ip2.TRANSFORMS if n != "reference_bins"]))
    print(kind, amp, seed, "genie", round(r["genie"], 3), flush=True)
    return r


def main():
    out = Path(sys.argv[1])
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    rows = Parallel(n_jobs=jobs)(delayed(run)(k, a, s) for k in KINDS for a in AMPS for s in range(2))
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    m = df.drop(columns="seed").groupby(["kind", "amp"]).mean()
    pd.set_option("display.width", 250)
    print("\nbits (mean of 2 synthetic participants)\n", m.T.round(2).to_string())
    eff = m.drop(columns="genie").div(m.genie.clip(lower=1e-9), axis=0).clip(-1, 2)
    print("\nefficiency = bits / genie bits\n", eff.T.round(2).to_string())
    eff.T.round(3).to_csv(out.with_name(out.stem + "_efficiency.csv"))


if __name__ == "__main__":
    main()
