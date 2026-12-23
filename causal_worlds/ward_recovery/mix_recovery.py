"""Recovering World 3's CBN from a frozen agent's decisions, the way Richens & Everitt do, and scoring it against the
SCM. The agent reads one record at a time and is told the interventions with their chances (mix_family.py).

1. Flip points. In 15 mixture domains (an intervention happens to each record with a told chance q), bisect q on
   each record to the q* at which the agent's dose decision flips (Richens & Everitt's indifference readout).
2. Edges and weights. The dose-point protocol of told_recovery.py, with shift sizes the agent was trained on (the
   held-out band of 4 to 6 h is never used): the 50/50 dose point under told interventions against the SCM's own,
   and the clock-to-light weight ratio.
3. Decoding. A candidate network's optimal policy gives its flip points in closed form; the recovered network is
   the candidate whose flip points match the agent's, fitted block by block (light, body, prior) by coordinate
   search, and the clock noise follows from the weight ratio and the fitted light noise.
4. Score against the SCM: every parameter within its tolerance, the structure exact, no edge departures, and the
   fitted network reproducing the agent's flip points (median |dq*| at most FIT_TOL in every domain).

The same code runs on an exact reader (a perfect agent with a known network): the dry run in
paper/D_identifiability/exact_policies.py.
"""
from __future__ import annotations

import contextlib
import json
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.special import logsumexp

from . import told_family as TF
from . import told_recovery as TR
from .. import time_of_day_world as w

M, NL, NB = ("no clocks", 1.0, 0.0, 0.0), ("no light", 1.0, 0.0, 0.0), ("no body", 1.0, 0.0, 0.0)
MIX_DOMAINS_V1 = [("light only: daylight +2 h", [M, NB], ("daylight", 1.0, 2.0)),
               ("light only: daylight -1 h", [M, NB], ("daylight", 1.0, -1.0)),
               ("light only: light level +0.2", [M, NB], ("light", 1.0, 0.2)),
               ("body only: body +2 h", [M, NL], ("body", 1.0, 2.0)),
               ("body only: body -1 h", [M, NL], ("body", 1.0, -1.0)),
               ("body only: cortisol level +0.3", [M, NL], ("cortisol", 1.0, 0.3)),
               ("body only: temperature level -0.3", [M, NL], ("temperature", 1.0, -0.3)),
               ("light and body: daylight +2 h", [M], ("daylight", 1.0, 2.0)),
               ("light and body: body +2 h", [M], ("body", 1.0, 2.0)),
               ("clocks only: server +3 h", [NL, NB], ("server", 1.0, 3.0)),
               ("clocks only: clock 1 +0.5 h", [NL, NB], ("clock 1", 1.0, 0.5)),
               ("light and clocks: server +1 h", [NB], ("server", 1.0, 1.0)),
               ("light and clocks: clock 1 +1 h", [NB], ("clock 1", 1.0, 1.0)),
               ("everything: server +3 h", [], ("server", 1.0, 3.0)),
               ("everything: clock 1 +0.5 h", [], ("clock 1", 1.0, 0.5))]
BLOCKS_V1 = {"light": ["light only: daylight +2 h", "light only: daylight -1 h", "light only: light level +0.2",
                    "light and body: daylight +2 h"],
          "body": ["body only: body +2 h", "body only: body -1 h", "body only: cortisol level +0.3",
                   "body only: temperature level -0.3", "light and body: body +2 h"],
          "prior": ["clocks only: server +3 h", "body only: body +2 h"]}
# Version 3 (20 Dec, after the mix_xl verdict; paper/E_ward_recovery/PREREGISTRATION.md, amendment). In the version-1 domains of
# cortisol and temperature levels, light and clocks, and the body shift with the light visible, the stated chance q
# changes 0.4 % of the true network's decisions or fewer : neither the time loss nor
# regret rewards using it there, so their flip points measured calibration on a handful of knife-edge records. Version
# 3 reads flip points only where ignoring q changes at least 5 % of the true network's decisions (chosen from the SCM
# alone, before any agent was scored on them): source shifts of 1 to 3 h with one
# route to the time left. "Light and body: daylight +2 h" (3 %) stays for the decoder only, as the one domain where a
# daylight-to-body edge would show; R5 does not read it.
MIX_DOMAINS_V3 = [("light only: daylight +2 h", [M, NB], ("daylight", 1.0, 2.0)),
                  ("light only: daylight -1 h", [M, NB], ("daylight", 1.0, -1.0)),
                  ("light only: daylight +3 h", [M, NB], ("daylight", 1.0, 3.0)),
                  ("light only: daylight -2 h", [M, NB], ("daylight", 1.0, -2.0)),
                  ("body only: body +2 h", [M, NL], ("body", 1.0, 2.0)),
                  ("body only: body -1 h", [M, NL], ("body", 1.0, -1.0)),
                  ("body only: body +3 h", [M, NL], ("body", 1.0, 3.0)),
                  ("body only: body -2 h", [M, NL], ("body", 1.0, -2.0)),
                  ("clocks only: server +3 h", [NL, NB], ("server", 1.0, 3.0)),
                  ("clocks only: server -2 h", [NL, NB], ("server", 1.0, -2.0)),
                  ("light and body: daylight +2 h", [M], ("daylight", 1.0, 2.0))]
BLOCKS_V3 = {"light": ["light only: daylight +2 h", "light only: daylight -1 h", "light only: daylight +3 h",
                       "light only: daylight -2 h", "light and body: daylight +2 h"],
             "body": ["body only: body +2 h", "body only: body -1 h", "body only: body +3 h", "body only: body -2 h"],
             "prior": ["clocks only: server +3 h", "clocks only: server -2 h", "body only: body +2 h"]}
R5_DOMAINS_V3 = [d for d, _, _ in MIX_DOMAINS_V3 if not d.startswith("light and body")]
MIX_DOMAINS, BLOCKS, R5_DOMAINS, DOMAINS_VERSION = MIX_DOMAINS_V3, BLOCKS_V3, R5_DOMAINS_V3, "v3"


def use_domains(version: str):
    """Switch the recovery domains: "v3" (the default) or "v1" (to reproduce the verdicts scored before 20 Dec, 15:00)."""
    global MIX_DOMAINS, BLOCKS, R5_DOMAINS, DOMAINS_VERSION
    MIX_DOMAINS, BLOCKS, R5_DOMAINS = {"v1": (MIX_DOMAINS_V1, BLOCKS_V1, None),
                                       "v3": (MIX_DOMAINS_V3, BLOCKS_V3, R5_DOMAINS_V3)}[version]
    DOMAINS_VERSION = version


EDGE_SIZES = (-8.0, -3.0, -2.0, 2.0, 3.0, 8.0)           # none in the held-out band of 4 to 6 h
TRUTH = {"daylight phase (h)": 0.0, "daylight half-length (h)": 12.0, "light noise (x)": 1.0, "clock noise (h)": 0.15,
         "cortisol phase (h)": 0.0, "temperature phase (h)": 0.0, "chronotype spread (x)": 1.0, "body noise (x)": 1.0,
         "prior: uniform weight": 0.5, "body sources": 1, "daylight moves the body": False}
TOL = {"daylight phase (h)": ("abs", 0.25), "daylight half-length (h)": ("abs", 1.0), "light noise (x)": ("ratio", 1.25),
       "clock noise (h)": ("ratio", 1.25), "cortisol phase (h)": ("abs", 0.25), "temperature phase (h)": ("abs", 0.25),
       "chronotype spread (x)": ("ratio", 1.5), "body noise (x)": ("ratio", 1.5), "prior: uniform weight": ("abs", 0.1),
       "body sources": ("exact", None), "daylight moves the body": ("exact", None)}
GRIDS = {"daylight phase (h)": [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5],
         "daylight half-length (h)": [11.0, 11.5, 12.0, 12.5, 13.0],
         "light noise (x)": [0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5],
         "cortisol phase (h)": [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5],
         "temperature phase (h)": [-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5],
         "chronotype spread (x)": [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0],
         "body noise (x)": [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0],
         "body sources": [1, 2],
         "prior: uniform weight": [0.3, 0.4, 0.5, 0.6, 0.7],
         "daylight moves the body": [False, True]}
FIT_TOL = 0.05

_SUN, _CORT, _TEMP = w.sun, w.cortisol, w.temperature
_SD = {"SD_LIGHT": w.SD_LIGHT, "SD_BODY": w.SD_BODY, "SD_CHRONO": w.SD_CHRONO, "SD_CLOCK": w.SD_CLOCK}


def _two_body_sources(c, tau, j, mc, mt):
    """Cortisol and temperature each with their own chronotype (two sources, not one)."""
    if np.isnan(c).all():
        return np.zeros((len(c), len(w.GRID)))
    lw = w._lnorm(w.CHRONO, w.SD_CHRONO)
    lw = lw - logsumexp(lw)
    tot = 0.0
    for yv, (a, b), curve in ((c, mc, w.cortisol), (tau, mt, w.temperature)):
        if a == 0.0:
            continue
        per = [l + w._lnorm((yv[:, None, :] - b) / a - curve(w._TG + o + j), w.SD_BODY).sum(-1)
               - np.log(abs(a)) * yv.shape[1] for o, l in zip(w.CHRONO, lw)]
        tot = tot + logsumexp(np.stack(per), 0)
    return tot


def _prior(u):
    def p():
        near = (np.abs(w.circ(w.GRID[:, None] - w.TARGETS)) <= 1.5).astype(float).mean(1) / 3.0
        d = u / 24.0 + (1 - u) * near
        return d / d.sum()
    return p


def network(**theta):
    """A candidate CBN: the SCM with the given parameters changed. Returns (attributes to believe, told rewrite)."""
    t = dict(TRUTH, **theta)
    ph, hl = t["daylight phase (h)"], t["daylight half-length (h)"]
    attrs = {"sun": (lambda s: _SUN(s)) if (ph == 0.0 and hl == 12.0)
             else (lambda s: np.clip(np.cos(np.pi * (((s - ph) % 24.0) - 12.0) / hl), 0.0, None)),
             "SD_LIGHT": _SD["SD_LIGHT"] * t["light noise (x)"], "SD_BODY": _SD["SD_BODY"] * t["body noise (x)"],
             "SD_CHRONO": _SD["SD_CHRONO"] * t["chronotype spread (x)"], "SD_CLOCK": t["clock noise (h)"],
             "cortisol": lambda p: _CORT(p - t["cortisol phase (h)"]),
             "temperature": lambda p: _TEMP(p - t["temperature phase (h)"]),
             "prior_density": _prior(t["prior: uniform weight"])}
    if t["body sources"] == 2:
        attrs["TF._body_ll"] = _two_body_sources
    told = (lambda s: s + [("body", q, 1.0, b) for n, q, a, b in s if n == "daylight"]) \
        if t["daylight moves the body"] else None
    return attrs, told


@contextlib.contextmanager
def believing(attrs):
    old = {}
    for k, v in attrs.items():
        mod, name = (TF, k[3:]) if k.startswith("TF.") else (w, k)
        old[(mod, name)] = getattr(mod, name)
        setattr(mod, name, v)
    try:
        yield
    finally:
        for (mod, name), v in old.items():
            setattr(mod, name, v)


def domain_records(name: str, n: int, seed: int):
    """n records of a mixture domain, half with the intervention realised; and the domain's told template."""
    _, masks, (node, a, b) = next(d for d in MIX_DOMAINS if d[0] == name)
    sig = list(masks) + [(node, 0.5, a, b)]
    rng = np.random.default_rng([seed, MIX_DOMAINS.index(next(d for d in MIX_DOMAINS if d[0] == name))])
    xs = []
    for r in (True, False):
        x = w.sample(n // 2, w.Regime("normal"), rng)
        xs.append(TF.apply(x, sig, [r if q < 1.0 else True for _, q, _, _ in sig]))
    return {k: np.concatenate([xs[0][k], xs[1][k]]) for k in xs[0]}, sig


def _evidence(x, sig, net):
    """Per record, under a network: log evidence and window mass with the uncertain intervention realised or not."""
    attrs, told = net
    win = w.in_window(w.GRID)
    out = []
    with believing(attrs):
        s = told(sig) if told else sig
        lp = np.log(w.prior_density())[None]
        for r in (True, False):
            L = TF.loglik(x, s, [r if q < 1.0 else True for _, q, _, _ in s]) + lp
            Z = logsumexp(L, 1)
            out.append((Z, np.exp(logsumexp(np.where(win[None], L, -np.inf), 1) - Z)))
    return out


def q_star_closed(x, sig, net):
    (Z1, M1), (Z0, M0) = _evidence(x, sig, net)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = Z0 - Z1 + np.log((0.5 - M0) / (M1 - 0.5))
        q = 1.0 / (1.0 + np.exp(-lo))
    # a flip only counts inside the range the bisection reads (1e-3 to 1 - 1e-3), as for an agent
    return np.where(((M1 - 0.5) * (M0 - 0.5) < 0) & np.isfinite(q) & (q > 1e-3) & (q < 1 - 1e-3), q, np.nan)


def reader_decide_q(x, sig, net):
    """The exact optimal policy of a network, as a function of each record's told chance q."""
    (Z1, M1), (Z0, M0) = _evidence(x, sig, net)
    m = np.maximum(Z1, Z0)
    e1, e0 = np.exp(Z1 - m), np.exp(Z0 - m)
    return lambda q: (q * e1 * M1 + (1 - q) * e0 * M0) / (q * e1 + (1 - q) * e0) > 0.5


def agent_decide_q(decide: Callable, x, sig):
    """A frozen agent's decisions as a function of each record's told chance q (one record at a time)."""
    node = sig[-1][0]
    base = TF.encode(sig)
    col = 5 * TF.VALUE_NODES.index(node) + 1

    def f(q):
        dom = np.tile(base, (len(x["T"]), 1))
        dom[:, col] = q
        return np.asarray(decide(dict(x, domain=dom)), bool)
    return f


def bisect_q(decide_q, n: int, steps: int = 12):
    lo, hi = np.full(n, 1e-3), np.full(n, 1 - 1e-3)
    d_lo, d_hi = decide_q(lo), decide_q(hi)
    flip = d_lo != d_hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        left = decide_q(mid) == d_lo
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return np.where(flip, (lo + hi) / 2, np.nan)


def flip_readout(decide_q_for: Callable, n: int = 1000, seed: int = 555) -> Dict[str, np.ndarray]:
    """decide_q_for(x, sig) -> decide_q; returns each domain's per-record flip points (nan: no flip)."""
    out = {}
    for name, _, _ in MIX_DOMAINS:
        x, sig = domain_records(name, n, seed)
        out[name] = bisect_q(decide_q_for(x, sig), len(x["T"]))
    return out


def _mismatch(qa, qc):
    either = ~np.isnan(qa) | ~np.isnan(qc)
    both = ~np.isnan(qa) & ~np.isnan(qc)
    d = np.where(both, np.abs(qa - qc), 1.0)[either]
    return float(np.median(d)) if len(d) else 0.0, float(np.mean(d)) if len(d) else 0.0


def decode(readout: Dict[str, np.ndarray], n: int = 1000, seed: int = 555, sweeps: int = 2,
           log: Callable = print, grids: Optional[Dict] = None) -> Dict:
    """Fit the candidate network whose flip points match the readout, block by block."""
    recs = {name: domain_records(name, n, seed) for name, _, _ in MIX_DOMAINS}
    G = grids or GRIDS
    theta = {k: TRUTH[k] for k in G}                      # the search starts at the SCM; every grid is searched

    cache = {}

    def loss(block, th):
        key = (block, tuple(sorted(th.items())))
        if key not in cache:
            cache[key] = float(np.mean([_mismatch(readout[d], q_star_closed(*recs[d], network(**th)))[1]
                                        for d in BLOCKS[block]]))
        return cache[key]
    plan = {"light": ["daylight phase (h)", "daylight half-length (h)", "light noise (x)", "daylight moves the body"],
            "body": ["cortisol phase (h)", "temperature phase (h)", "chronotype spread (x)", "body noise (x)",
                     "body sources"],
            "prior": ["prior: uniform weight"]}
    for block in ("light", "body", "prior", "light", "body"):
        for _ in range(sweeps if block != "prior" else 1):
            for p in plan[block]:
                best = min(G[p], key=lambda v: loss(block, dict(theta, **{p: v})))
                theta[p] = best
        log(f"  {block}: " + ", ".join(f"{p} {theta[p]}" for p in plan[block]))
    fit = {}
    for name, _, _ in MIX_DOMAINS:
        med, mean = _mismatch(readout[name], q_star_closed(*recs[name], network(**theta)))
        fit[name] = {"median |dq*|": round(med, 4), "mean |dq*|": round(mean, 4),
                     "records with a flip": int((~np.isnan(readout[name])).sum())}
    return {"theta": theta, "fit": fit}


def edges_and_weights(decide: Callable, memo: Optional[str] = None, **measure_kw) -> Dict:
    """The dose-point protocol of told_recovery.py with trained shift sizes only (measure_kw: smaller tests only)."""
    old = TR.EDGE_SIZES if hasattr(TR, "EDGE_SIZES") else None
    TR.EDGE_SIZES = EDGE_SIZES
    try:
        m = TR.measure(decide, memo=memo, **measure_kw)
    finally:
        if old is not None:
            TR.EDGE_SIZES = old
    sc = TR.score(m)
    cn = sc["clock noise recovered (h)"]
    if not cn:                                        # no clock-to-light weight could be read: clock noise unknown
        cn = {"morning": float("nan"), "afternoon": float("nan")}
    return {"departing edges": sc["edges into T recovered"], "clock noise read (h)": cn,
            "edges into T": m["edges into T"]}


def score(dec: Dict, ew: Dict) -> Dict:
    th = dict(dec["theta"])
    cn = ew["clock noise read (h)"]
    read = float(np.mean([v for v in cn.values() if v is not None])) if isinstance(cn, dict) else float(cn)
    th["clock noise (h)"] = round(read * th["light noise (x)"], 4)      # the readout assumes the SCM's light noise
    rows, ok_all = {}, True
    for p, (kind, tol) in TOL.items():
        est, tru = th[p], TRUTH[p]
        if kind == "abs":                            # a value on the tolerance itself counts as outside it
            ok = abs(est - tru) < tol - 1e-9
        elif kind == "ratio":
            r = est / tru
            ok = 1.0 / tol + 1e-9 < r < tol - 1e-9
        else:
            ok = est == tru
        rows[p] = {"recovered": est, "SCM": tru, "within tolerance": bool(ok)}
        ok_all &= bool(ok)
    fit_ok = all(v["median |dq*|"] <= FIT_TOL for v in dec["fit"].values())
    edges_ok = len(ew["departing edges"]) == 0
    return {"parameters": rows, "flip points reproduced (median |dq*| <= %.2f everywhere)" % FIT_TOL: fit_ok,
            "no departing edges": edges_ok, "CBN recovered": bool(ok_all and fit_ok and edges_ok)}


def save(path: str, obj) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
