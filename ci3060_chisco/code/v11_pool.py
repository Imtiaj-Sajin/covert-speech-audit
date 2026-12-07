"""v11 pooling rules (flags 2 and 3 of docs/v11_plan.md). Used by code/v11.py and, offline, by code/v11_offline.py.

All rules use only one outer fold's training trials: the inner log-probabilities of the experts on v8's grouped
inner folds (up to 4 groups of training blocks; a trial is scored only if its class occurs in the other groups).

  pool      v8's rule: non-negative ML weights of the log-linear pool (v7_dev.pool_weights).
  floor     (flag 2) the same ML fit, constrained so that the best inner single expert b keeps at least its
            inner-CV share of the total weight: a_b / sum(a) >= s_b, s_b = (acc_b - chance)+ / sum_k (acc_k - chance)+
            (acc = inner balanced accuracy). Ties for best: first in the expert order.
  fallback  (flag 3) use the pool (plain or floor) only if its cross-fitted inner balanced accuracy (weights fitted on
            the other inner groups) beats the best single expert's inner balanced accuracy by MARGIN; otherwise use
            that single expert. MARGIN = 0.01 (1 point), fixed before any outer result was seen.
            If the pool cannot be cross-fitted (one inner group) the pool is used.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

from v7_dev import norm, pool_weights

MARGIN = 0.01


def inner_groups(y, block, tr):
    """v8's grouped inner folds: group id per training trial (-1 elsewhere) and the 'seen' mask."""
    n = len(y)
    g = np.full(n, -1)
    seen = np.zeros(n, bool)
    ub = np.unique(block[tr])
    for i, grp in enumerate(np.array_split(ub, min(4, len(ub)))):
        ite, itr = tr & np.isin(block, grp), tr & ~np.isin(block, grp)
        g[ite] = i
        seen[ite] = np.isin(y[ite], y[itr])
    return g, seen


def bacc(y, lp):
    return balanced_accuracy_score(y, lp.argmax(1))


def shares(scores, chance):
    s = np.maximum(np.asarray(scores) - chance, 0)
    return s / s.sum() if s.sum() > 0 else np.full(len(s), 1 / len(s))


def floor_weights(L, y, b, s):
    """ML weights (as pool_weights, same ridge) with a_k >= 0 and a_b >= s * sum(a)."""
    a0 = pool_weights(L, y)
    if a0.sum() <= 0 or a0[b] >= s * a0.sum() - 1e-12:
        return a0

    def nll(a):
        z = norm(np.tensordot(a, L, 1))
        grad = np.einsum("knc,nc->k", L, np.exp(z)) - L[:, np.arange(len(y)), y].sum(1)
        return -z[np.arange(len(y)), y].sum() + 0.5 * (a @ a), grad + a

    e = np.zeros(len(L)); e[b] = 1
    cons = {"type": "ineq", "fun": lambda a: a[b] - s * a.sum(), "jac": lambda a: e - s}
    start = a0.copy()
    start[b] = s / max(1 - s, 1e-9) * (a0.sum() - a0[b]) + 1e-6    # feasible start
    r = minimize(nll, start, jac=True, method="SLSQP", bounds=[(0, None)] * len(L), constraints=[cons],
                 options={"maxiter": 500})
    a = np.maximum(r.x, 0)
    if a[b] < s * a.sum():                                            # numerical slack: project onto the constraint
        a[b] = s / max(1 - s, 1e-9) * (a.sum() - a[b])
    return a


def fit_rule(L, y, C, rule):
    """weights for 'pool' or 'floor' from inner log-probs L (K, n, C)."""
    if rule == "pool":
        return pool_weights(L, y)
    sc = [bacc(y, L[k]) for k in range(len(L))]
    b = int(np.argmax(sc))
    return floor_weights(L, y, b, shares(sc, 1 / C)[b])


def crossfit(L, y, g, C, rule):
    if len(np.unique(g)) < 2:
        return None
    p = np.zeros((len(y), C))
    for h in np.unique(g):
        a = fit_rule(L[:, g != h], y[g != h], C, rule)
        p[g == h] = np.tensordot(a, L[:, g == h], 1)
    return bacc(y, p)


def decide(Lin, y, g, Lte, margin=MARGIN):
    """Lin (K, m, C) inner log-probs of the seen training trials with labels y, inner groups g; Lte (K, n_te, C).
    Returns test log-probs of every variant, plus the fold's diagnostics."""
    K, _, C = Lin.shape
    sc = np.array([bacc(y, Lin[k]) for k in range(K)])
    b = int(np.argmax(sc))
    out, info = {}, {"best": b, "best_inner": sc[b]}
    for rule in ("pool", "floor"):
        a = fit_rule(Lin, y, C, rule)
        out[rule] = np.tensordot(a, Lte, 1)
        cf = crossfit(Lin, y, g, C, rule)
        info[f"cf_{rule}"] = cf
        info[f"w_{rule}"] = a
        use_pool = cf is None or cf >= sc[b] + margin
        out[f"fb_{rule}"] = out[rule] if use_pool else Lte[b]
        info[f"fb_{rule}_pool"] = use_pool
    out["best"] = Lte[b]
    return out, info
