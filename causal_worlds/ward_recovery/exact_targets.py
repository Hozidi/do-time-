"""Exact-posterior training targets (21 Dec 2026, pre-registration Amendment 5).

For each training record, the exact told posterior over the 288 five-minute slots, computed from the SCM: the told
reader's calculation, each record its own ward (told_family.told_posterior with k = 1), vectorised over a group of
records that share one told intervention. Averaged over the times a record could have drawn, the log loss on the
drawn slot equals the cross-entropy with this posterior plus a constant, so both targets have the same optimum; this
one has no label noise.
"""
import numpy as np
from scipy.special import logsumexp

from . import told_family as TF
from .. import time_of_day_world as w


def record_posteriors(x, sigma) -> np.ndarray:
    """(n, G) posterior over the time now for each record of x, all told the same sigma. told_family.loglik reads a
    masked route as missing only if it is missing in every record it is given, so records are taken in groups with
    the same missing routes (with a masked route told with chance q < 1, a group holds both kinds)."""
    n = len(x["T"])
    sig = np.stack([np.isnan(x[k].reshape(n, -1)).all(1) for k in ("clocks", "light", "cort")], 1)
    out = np.zeros((n, len(w.GRID)))
    for pattern in np.unique(sig, axis=0):
        idx = np.where((sig == pattern).all(1))[0]
        xs = {k: v[idx] for k, v in x.items() if isinstance(v, np.ndarray) and len(v) == n}
        out[idx] = _posteriors(xs, sigma)
    return out


def _posteriors(x, sigma) -> np.ndarray:
    lp = np.log(w.prior_density())[None, None]
    unsure = [i for i, (_, q, _, _) in enumerate(sigma) if 0.0 < q < 1.0]
    Ls, lprs = [], []
    for bits in range(2 ** len(unsure)):
        r = [q >= 1.0 for _, q, _, _ in sigma]
        lpr = 0.0
        for jj, i in enumerate(unsure):
            r[i] = bool((bits >> jj) & 1)
            lpr += np.log(sigma[i][1] if r[i] else 1.0 - sigma[i][1])
        Ls.append(TF.loglik(x, sigma, r))
        lprs.append(lpr)
    L = np.stack(Ls, 1) + lp                                     # (n, C, G)
    M = logsumexp(L, 2)                                          # (n, C)
    Wt = np.nan_to_num(M, nan=-np.inf) + np.array(lprs)[None]
    Wt = np.exp(Wt - logsumexp(Wt, 1, keepdims=True))
    with np.errstate(invalid="ignore"):
        return np.einsum("nc,ncg->ng", Wt, np.nan_to_num(np.exp(L - M[..., None])))
