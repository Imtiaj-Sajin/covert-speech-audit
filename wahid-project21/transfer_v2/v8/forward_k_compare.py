"""Deep expert vs v8 experts, KaraOne overt, six development participants. Run from the v8 folder."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score as bacc
from v7_dev import pool_weights
from v8 import NAMES

S = ["MM05", "MM08", "MM09", "MM10", "MM11", "MM12"]
acc, phi, only = {}, {}, {}
for s in S:
    v = np.load(f"../out_v8/karaone_overt_sub-{s}.npz"); d = np.load(f"../out_deep/karaone_overt_sub-{s}.npz")
    y, sc = v["y"], v["scored"]
    assert (y == d["y"]).all() and (sc == d["scored"]).all()
    bs = [int(k[3:]) for k in v.files if k.startswith("tr_")]
    for b in bs:
        assert (v[f"tr_{b}"] == d[f"tr_{b}"]).all() and (v[f"te_{b}"] == d[f"te_{b}"]).all()
    pred = {k: v[f"test_{k}"][sc].argmax(1) for k in NAMES}
    pred["pool"] = v["pool"][sc].argmax(1); pred["deep"] = d["test_deep"][sc].argmax(1)
    for label, names in (("repool7", NAMES), ("hybrid8", NAMES + ["deep"])):
        out = np.zeros_like(v["pool"])
        for b in bs:
            tr, te, ub = v[f"tr_{b}"], v[f"te_{b}"], np.unique(v["block"][v[f"tr_{b}"]])
            seen = np.zeros(len(y), bool)
            for g in np.array_split(ub, min(4, len(ub))):
                i, o = tr & np.isin(v["block"], g), tr & ~np.isin(v["block"], g)
                seen[i] = np.isin(y[i], y[o])
            src = lambda k: d if k == "deep" else v
            L = np.stack([src(k)[f"inner_{k}_{b}"] for k in names]).astype(float)[:, seen[tr]]
            a = pool_weights(L, y[tr & seen])
            out[te] = np.tensordot(a, np.stack([src(k)[f"test_{k}"][te] for k in names]), 1)
        pred[label] = out[sc].argmax(1)
    right = {k: p == y[sc] for k, p in pred.items()}
    for k, p in pred.items():
        acc.setdefault(k, []).append(100 * bacc(y[sc], p))
    for k in NAMES + ["pool"]:
        phi.setdefault(k, []).append(np.corrcoef(right["deep"], right[k])[0, 1])
        only.setdefault(k, []).append((np.mean(right["deep"] & ~right[k]), np.mean(~right["deep"] & right[k])))
    phi.setdefault("x~xtw (reference)", []).append(np.corrcoef(right["x"], right["xtw"])[0, 1])
print("balanced acc: mean | " + " ".join(S))
for k, a in acc.items():
    print(f"{k:8s} {np.mean(a):5.2f} | " + " ".join(f"{v:.1f}" for v in a))
print("repool7 vs v8 pool check: mean difference", round(float(np.mean(np.subtract(acc['repool7'], acc['pool']))), 3))
for k, v in phi.items():
    extra = "" if k not in only else " deep-only right {:.1f}%, other-only right {:.1f}%".format(*(100 * np.mean(only[k], 0)))
    print(f"correct/incorrect correlation deep~{k}: {np.mean(v):.2f}{extra}" if k in only else f"{k}: {np.mean(v):.2f}")
