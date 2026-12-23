# Exact-target code as it ran in the 20 December pilots. It has a defect (pre-registration Amendment 6): with a
# masked route told with chance q < 1, records that had it masked got an all-zero target (0.58 % of records).
# The fixed version is causal_worlds/ward_recovery/exact_targets.py.
"""Exact told posterior per record (each record its own ward, as the told reader), vectorised over a group."""
import numpy as np
from scipy.special import logsumexp
from causal_worlds import time_of_day_world as w
from causal_worlds.ward_recovery import told_family as TF

def record_posteriors(x, sigma):
    """(n, G) posterior over the time now for each record of x, all told the same sigma; each record is its own ward."""
    lp = np.log(w.prior_density())[None, None]
    unsure = [i for i, (_, q, _, _) in enumerate(sigma) if 0.0 < q < 1.0]
    Ls, lprs = [], []
    for bits in range(2 ** len(unsure)):
        r = [q >= 1.0 for _, q, _, _ in sigma]
        lpr = 0.0
        for jj, i in enumerate(unsure):
            r[i] = bool((bits >> jj) & 1)
            lpr += np.log(sigma[i][1] if r[i] else 1.0 - sigma[i][1])
        Ls.append(TF.loglik(x, sigma, r)); lprs.append(lpr)
    L = np.stack(Ls, 1) + lp                                     # (n, C, G)
    M = logsumexp(L, 2)                                          # (n, C)
    Wt = np.nan_to_num(M, nan=-np.inf) + np.array(lprs)[None]
    Wt = np.exp(Wt - logsumexp(Wt, 1, keepdims=True))
    return np.einsum("nc,ncg->ng", Wt, np.nan_to_num(np.exp(L - M[..., None])))
