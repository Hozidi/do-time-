"""
Numpy-only half of Experiment 1: the closed-form theory (total correlations and crossovers of the exact Gaussian
posterior) and the summaries of a PFN run's per-task values. Importable without torch, so the tables can be built
on any laptop.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

NMAX = 8
LENGTHS = [2, 3, 5, 8]
FAMILIES = ["gauss", "logn0.25", "logn0.5", "logn1.0"]
ANCHORS = ["none", "first", "last"]


def theory_gaps(N: int, r, anchor: str = "none", anchor_ratio: float = 0.01):
    """Total correlations (clock, delay) of the exact posterior at noise ratio r = sigma/tau (tau = 1)."""
    r = np.atleast_1d(np.asarray(r, float))
    Dm = np.eye(N) - np.eye(N, k=-1)
    out_c, out_d = [], []
    for ri in r:
        sd = np.full(N, ri)
        if anchor != "none":
            sd[0 if anchor == "first" else N - 1] = anchor_ratio
        S = np.linalg.inv(np.diag(1 / sd ** 2) + Dm.T @ Dm)
        ld = np.linalg.slogdet(S)[1]
        Sd = Dm @ S @ Dm.T
        out_c.append(0.5 * (np.log(np.diag(S)).sum() - ld))
        out_d.append(0.5 * (np.log(np.diag(Sd)).sum() - ld))
    return np.array(out_c), np.array(out_d)


def theory_crossover(N: int, anchor: str = "none", lo: float = 0.05, hi: float = 20.0) -> float:
    """r at which the clock and delay heads' gaps are equal (bisection on log r); nan if there is none."""
    g = lambda r: float(np.subtract(*theory_gaps(N, r, anchor))[0])
    a, b = math.log(lo), math.log(hi)
    if max(abs(g(math.exp(a))), abs(g(math.exp(b)))) < 1e-6:     # e.g. 2 events, first pinned: nothing to cross
        return float("nan")
    if np.sign(g(math.exp(a))) == np.sign(g(math.exp(b))):
        return float("nan")
    for _ in range(80):
        c = 0.5 * (a + b)
        if np.sign(g(math.exp(c))) == np.sign(g(math.exp(a))):
            a = c
        else:
            b = c
    return math.exp(0.5 * (a + b))


def _sel(ev, N=None, family=None, anchor=None):
    s = np.ones(len(ev["N"]), bool)
    if N is not None:
        s &= ev["N"] == N
    if family is not None:
        s &= ev["family"] == FAMILIES.index(family)
    if anchor is not None:
        s &= ev["anchor"] == ANCHORS.index(anchor)
    return s


def learned_crossover(r, gap_clock, gap_delay, nbins=24, lo=0.1, hi=5.0) -> float:
    """r where (clock gap - delay gap) crosses zero upwards. Binned means on log r are smoothed by a cubic fit
    (weighted by bin counts), so a noisy bin cannot fake a crossing; the root is found by bisection."""
    edges = np.linspace(math.log(lo), math.log(hi), nbins + 1)
    x, diff = np.log(r), gap_clock - gap_delay
    mids, means, counts = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if m.sum() >= 5:
            mids.append(0.5 * (a + b)); means.append(float(np.mean(diff[m]))); counts.append(m.sum())
    if len(mids) < 6:
        return float("nan")
    c = np.polyfit(mids, means, 3, w=np.sqrt(counts))
    f = lambda v: np.polyval(c, v)
    grid = np.linspace(mids[0], mids[-1], 400)
    up = np.where((f(grid[:-1]) < 0) & (f(grid[1:]) >= 0))[0]
    if not len(up):
        return float("nan")
    a, b = grid[up[0]], grid[up[0] + 1]
    for _ in range(60):
        m = 0.5 * (a + b)
        a, b = (m, b) if f(m) < 0 else (a, m)
    return float(math.exp(0.5 * (a + b)))


def summarise(ev: Dict[str, np.ndarray]) -> Dict:
    out = {"crossover": {}, "bridge": {}, "order": {}}
    for N in LENGTHS:
        s = _sel(ev, N, "gauss", "none")
        if not s.any():
            continue
        out["crossover"][N] = dict(
            learned=round(learned_crossover(ev["r"][s], ev["nll_clock"][s] - ev["nll_exact"][s],
                                            ev["nll_delay"][s] - ev["nll_exact"][s]), 3),
            theory=round(theory_crossover(N), 3),
            joint_gap_to_exact=round(float(np.mean(ev["nll_joint"][s] - ev["nll_exact"][s])), 3))
    s = _sel(ev, None, "gauss", "last") & (ev["N"] >= 3)
    x = np.log(1 / ev["anchor_ratio"][s])
    for k in (("clock", "delay", "joint") if s.sum() > 2 else ()):
        g = ev[f"nll_{k}"][s] - ev["nll_exact"][s]
        out["bridge"][k] = dict(mean_gap=round(float(g.mean()), 3), slope_vs_log_tau_over_sigma_a=round(
            float(np.polyfit(x, g, 1)[0]), 3))
    for fam in FAMILIES[1:]:
        s = _sel(ev, None, fam, "none") & (ev["N"] >= 3) & (ev["r"] >= 1.0)
        if not s.any():
            continue
        out["order"][fam] = {k: dict(violations=round(float(ev[f"viol_{k}"][s].mean()), 3),
                                     crps=round(float(ev[f"crps_{k}"][s].mean()), 4),
                                     nll=round(float(ev[f"nll_{k}"][s].mean()), 3)) for k in ("clock", "delay", "joint")}
    return out
