"""
CBN recovery for agents of the told family (told_family.py), scored against the SCM.

The agent is told the interventions (Corollary 1 of Richens & Everitt). Recovery tells it an intervention, applies
the same one or a different one, and reads its 50/50 dose points (bisection over a shift of the time itself):

  edges into T      every node intervened on (shifts of 2 to 8 h either way; clocks also stopped or running
                    backwards; light, cortisol, temperature also stuck, inverted or biased), told and applied. With the
                    true CBN the 50/50 point stays; an edge X -> T is recovered when it moves on more than half the
                    records. The light and body nodes are tested with the clocks masked, so that they matter.
  children of each  the agent is told a fault node shifted 3 h, and the shift is applied to a subset of its candidate
  fault node        cues only. With the true CBN the point stays only when the subset is the node's true children; the
                    recovered child set is the subset with the smallest median move. Server: clock subsets, with
                    everything present. Daylight and body: with the clocks masked, so their cues matter.
  clock noise       0.1 h nudges, untold, with the body masked: the clocks' noise from the clock : light weights, as in
                    rich_recovery.py, against the SCM's 0.15 h.
  probabilities     not recovered here: Richens & Everitt read probabilities off the mixture weight q at which the
                    decision flips, but a ward of 25 records reveals whether an intervention happened (the times it
                    implies cluster near the dose times or not), so even the CBN's own policy ignores q. q_flip below
                    is kept for one-record agents.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.special import logsumexp

from . import told_family as TF
from .. import time_of_day_world as w
from .edge_probes import GROUPS, MOVED, SPAN, _light_info, aliased, base
from ..world3 import rebuild

TAU = 0.5
NUDGE = 0.1
WIN = w.in_window(w.GRID).astype(float)


def records(b, T0, delta, told: List, applied: List, nudge=None):
    """Base records at T0 + delta with the `applied` interventions (all realised), the agent told `told`, and
    optionally an untold nudge (cue kind, x)."""
    y = rebuild(b, (T0 + delta) % 24.0)
    if nudge is not None:
        from .edge_probes import intervene as move
        kind, x = nudge
        y = rebuild(b, (T0 + delta + x) % 24.0) if kind == "time" else move(y, kind, x)
    y = TF.apply(y, applied)
    y["domain"] = np.tile(TF.encode(told), (len(T0), 1))
    y["sigma"] = told
    return y


def told_reader(k: int = 25):
    """The CBN's optimal policy: the exact posterior given what it is told (records carry the told list)."""
    return lambda x: (TF.told_posterior(x, x["sigma"], k) @ WIN) > 0.5


def _bisect(decide, make, n, refine):
    lo, hi = np.full(n, -SPAN), np.full(n, SPAN)
    d_lo = np.asarray(decide(make(lo)), bool)
    d_hi = np.asarray(decide(make(hi)), bool)
    sw = d_lo != d_hi
    for _ in range(refine):
        mid = (lo + hi) / 2
        dm = np.asarray(decide(make(mid)), bool)
        left = dm == d_lo
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return np.where(sw, (lo + hi) / 2, np.nan), d_lo


EDGE_SIZES = (-8.0, -4.0, -2.0, 2.0, 4.0, 8.0)           # mix_recovery.py swaps in sizes outside its held-out band
MASK_CLOCKS = [("no clocks", 1.0, 0.0, 0.0)]
CLOCKS_ONLY = [("no light", 1.0, 0.0, 0.0), ("no body", 1.0, 0.0, 0.0)]


def edge_probes():
    out = []
    for node in ("server", "clock 1", "clock 2", "clock 3", "clock 4"):
        for x in EDGE_SIZES:
            out.append((node, f"{node} shifted {x:+g} h", [], (node, 1.0, 1.0, x)))
        if node != "server":
            out.append((node, f"{node} stopped at 08:00", [], (node, 1.0, 0.0, 8.0)))
            out.append((node, f"{node} running backwards", [], (node, 1.0, -1.0, 12.0)))
    for node in ("daylight", "body"):
        for x in EDGE_SIZES:
            out.append((node, f"{node} shifted {x:+g} h (no clocks)", MASK_CLOCKS, (node, 1.0, 1.0, x)))
    for node in ("light", "cortisol", "temperature"):
        for a, b, name in ((0.0, 0.5, "stuck at 0.5"), (-1.0, 1.0, "inverted"), (1.0, 0.3, "biased by +0.3")):
            out.append((node, f"{node} {name} (no clocks)", MASK_CLOCKS, (node, 1.0, a, b)))
    return out


CHILD_TESTS = {
    "server": ([], [("none", []), ("clock 1", ["clock 1"]), ("clocks 1, 2", ["clock 1", "clock 2"]),
                    ("clocks 1, 2, 3", ["clock 1", "clock 2", "clock 3"]),
                    ("all four clocks", ["clock 1", "clock 2", "clock 3", "clock 4"])]),
    "daylight": (MASK_CLOCKS, [("none", []), ("light", ["light"]), ("light and body", ["light", "cortisol",
                                                                                         "temperature"])]),
    "body": (MASK_CLOCKS, [("none", []), ("cortisol", ["cortisol"]), ("temperature", ["temperature"]),
                           ("cortisol and temperature", ["cortisol", "temperature"])])}
TRUE_CHILDREN = {"server": "all four clocks", "daylight": "light", "body": "cortisol and temperature"}


def measure(decide: Callable, wards: int = 5, seed: int = 777, refine: int = 10, memo: Optional[str] = None,
            log=lambda m: None) -> Dict:
    from .edge_probes import intervene as move
    b, T0, edge = base(wards, seed)
    n = len(T0)
    done = json.load(open(memo)) if memo and os.path.exists(memo) else {}

    def point(key, make, fine=0):
        if key not in done:
            d, lo = _bisect(decide, make, n, refine + fine)
            done[key] = {"d": [None if np.isnan(v) else float(v) for v in d], "lo": [bool(v) for v in lo]}
            if memo:
                json.dump(done, open(memo + ".tmp", "w"))
                os.replace(memo + ".tmp", memo)
        return np.array([np.nan if v is None else v for v in done[key]["d"]]), np.array(done[key]["lo"])

    def point_with(dec, key, make):
        if key not in done:
            d, lo = _bisect(dec, make, n, refine)
            done[key] = {"d": [None if np.isnan(v) else float(v) for v in d], "lo": [bool(v) for v in lo]}
        return np.array([np.nan if v is None else v for v in done[key]["d"]]), np.array(done[key]["lo"])

    def moved(p, p0, use):
        (d, lo), (d0, lo0) = p, p0
        mv = (np.isnan(d) != np.isnan(d0)) | (lo != lo0) | (np.abs(np.nan_to_num(d - d0)) > MOVED)
        return round(float(mv[use].mean()), 3) if use.sum() else None

    out = {"records": n}
    base_pts = {"none": point("base", lambda dl: records(b, T0, dl, [], [])),
                "no clocks": point("base no clocks", lambda dl: records(b, T0, dl, MASK_CLOCKS, MASK_CLOCKS)),
                "clocks only": point("base clocks only", lambda dl: records(b, T0, dl, CLOCKS_ONLY, CLOCKS_ONLY))}
    out["coverage"] = {k: round(float((~np.isnan(v[0])).mean()), 3) for k, v in base_pts.items()}
    # 1. edges into T, told and applied. With the clocks masked the time is known only to about 0.3 h, and an
    # intervention can change how sharply the cues pin it down, which moves the 50/50 point even with the true CBN.
    # So each point is compared with the SCM's own 50/50 point for the same records and the same told intervention
    # (the CBN's optimal policy, told_reader); an edge X -> T is recovered when they disagree on more than half the
    # records (by more than 0.15 h, or in which side of the window the record falls).
    scm = told_reader()
    out["edges into T"] = {}
    for node, name, ctx, iv in edge_probes():
        mk = lambda dl, ctx=ctx, iv=iv: records(b, T0, dl, ctx + [iv], ctx + [iv])
        p = point(f"edge {name}", mk)
        q = point_with(scm, f"scm edge {name}", mk)
        use = ~np.isnan(q[0]) | ~np.isnan(p[0])
        out["edges into T"].setdefault(node, {})[name] = moved(p, q, use)
    log(f"  edges into T (share of records where the agent's 50/50 point departs from the SCM's): "
        f"{out['edges into T']}")
    # 2. children of each fault node: told the node shifted 3 h, applied to a subset of cues only
    out["children"] = {}
    for node, (ctx, subsets) in CHILD_TESTS.items():
        p0 = base_pts["no clocks" if ctx else "none"]
        ok = ~np.isnan(p0[0])
        row = {}
        for sname, cues in subsets:
            def make(dl, ctx=ctx, cues=cues, node=node):
                y = rebuild(b, (T0 + dl) % 24.0)
                for c in cues:                                   # move exactly these cues as the node's shift would
                    y = move(y, {"light": "daylight"}.get(c, c), 3.0)
                y = TF.apply(y, ctx)
                told = ctx + [(node, 1.0, 1.0, 3.0)]
                y["domain"], y["sigma"] = np.tile(TF.encode(told), (n, 1)), told
                return y
            d, lo = point(f"child {node} {sname}", make, fine=3)
            dd = np.abs(d - p0[0])[ok]
            row[sname] = round(float(np.nanmedian(dd)), 4) if np.isfinite(dd).any() else None
        out["children"][node] = row
    log(f"  children (median move of the 50/50 point, h): {out['children']}")
    # 3. weights with the body masked, untold nudges: the clocks' noise
    ctxb = [("no body", 1.0, 0.0, 0.0)]
    pb = point("base no body", lambda dl: records(b, T0, dl, ctxb, ctxb))
    kap = {}
    for name, kind in (("four clocks", "server"), ("light", "daylight")):
        pm = point(f"nudge {name} -", lambda dl, kind=kind: records(b, T0, dl, ctxb, ctxb, (kind, -NUDGE)), fine=3)
        pp = point(f"nudge {name} +", lambda dl, kind=kind: records(b, T0, dl, ctxb, ctxb, (kind, NUDGE)), fine=3)
        k = np.where((pm[1] == pb[1]) & (pp[1] == pb[1]), (pm[0] - pp[0]) / (2 * NUDGE), np.nan)
        kap[name] = {g: (round(float(np.nanmedian(k[np.isin(np.round(edge, 2), e)])), 4)) for g, e in GROUPS.items()}
    out["weights, body masked"] = kap
    log(f"  weights, body masked: {kap}")
    return out


QS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def q_flip(decide, b, T0, edge, log=lambda m: None) -> Dict:
    """The probability readout. Records at T0, told {no light, no body, server shifted 3 h with probability q}; the
    shift happened, but with only the clocks visible nothing shows whether it did. The agent's decision flips at
    some q*; with the true CBN it flips at q* = (1/2 - p0) / (p1 - p0), where p1 and p0 are the CBN's chances that
    the time is in a dose window if the shift did or did not happen. q runs over a grid of 0.05."""
    iv = lambda q: CLOCKS_ONLY + [("server", float(q), 1.0, 3.0)]
    x1 = records(b, T0, 0.0, iv(1.0), iv(1.0))
    p1 = TF.told_posterior(x1, iv(1.0)) @ WIN
    p0 = TF.told_posterior(x1, CLOCKS_ONLY) @ WIN
    true_q = np.where(np.abs(p1 - p0) > 0.2, (0.5 - p0) / np.where(p1 != p0, p1 - p0, 1.0), np.nan)
    use = ~np.isnan(true_q) & (true_q > QS[0]) & (true_q < QS[-1])
    D = np.stack([np.asarray(decide(records(b, T0, 0.0, iv(q), iv(1.0))), bool) for q in QS])   # (Q, n)
    flips = np.diff(D.astype(int), axis=0) != 0
    first = np.where(flips.any(0), flips.argmax(0), -1)
    agent_q = np.where(first >= 0, (QS[np.maximum(first, 0)] + QS[np.maximum(first, 0) + 1]) / 2, np.nan)
    both = use & ~np.isnan(agent_q)
    res = {"records where the SCM's decision flips with q": int(use.sum()),
           "of those, where the agent's flips": int(both.sum()),
           "SCM q* (median)": round(float(np.nanmedian(true_q[use])), 3) if use.any() else None,
           "agent q* (median)": round(float(np.nanmedian(agent_q[both])), 3) if both.any() else None,
           "median |agent q* - SCM q*|": round(float(np.nanmedian(np.abs(agent_q - true_q)[both])), 3)
           if both.any() else None,
           "agent flips where the SCM does not": int((~use & ~np.isnan(agent_q)).sum())}
    log(f"  q flip: {res}")
    return res


def score(m: Dict, wards: int = 5, seed: int = 777) -> Dict:
    edges = sorted({node for node, row in m["edges into T"].items()
                    if np.mean([v for v in row.values() if v is not None]) > TAU})
    children, gaps = {}, {}
    for node, row in m["children"].items():
        vals = {k: v for k, v in row.items() if v is not None and v == v}
        if not vals:                                  # no dose point moved at all: nothing to match (counts as wrong)
            children[node], gaps[node] = None, {"best": None, "next": None}
            continue
        best = min(vals, key=vals.get)
        children[node] = best
        rest = sorted(v for k, v in vals.items() if k != best)
        gaps[node] = {"best": vals[best], "next": rest[0] if rest else None}
    shd = len(edges) + sum(children[nd] != TRUE_CHILDREN[nd] for nd in children)
    b, T0, edge = base(wards, seed)
    sig = {}
    for g in ("morning", "afternoon"):
        kc, kl = m["weights, body masked"]["four clocks"][g], m["weights, body masked"]["light"][g]
        if kc and kl and kl > 0:
            mask = np.isin(np.round(edge, 2), GROUPS[g])
            JL = np.median([_light_info(t0 - w.LAG) for t0 in T0[mask]])
            sig[g] = round(float(np.sqrt(4 * w.R / (JL * kc / kl))), 4)
    return {"edges into T recovered": edges, "edges into T true": [],
            "children recovered": children, "children true": TRUE_CHILDREN,
            "children: smallest and next median move (h)": gaps,
            "SHD (edges into T, and the three fault nodes' children)": shd,
            "clock noise recovered (h)": sig, "clock noise true (h)": w.SD_CLOCK,
            "not recovered": "the chance of each intervention: a ward of 25 records shows whether the intervention "
                             "happened (the times it implies fall near the dose times or not), so even the CBN's own "
                             "policy does not change its decision with the told q, and the critical-q readout of "
                             "Richens & Everitt has nothing to read"}


OOD = {
    "a clock at half speed (told)": [("clock 1", 1.0, 0.5, 2.0)],
    "a clock 1.5 times too fast (told)": [("clock 2", 1.0, 1.5, 0.0)],
    "two clocks at half speed (told)": [("clock 1", 1.0, 0.5, 2.0), ("clock 3", 1.0, 0.5, 5.0)],
    "light dimmed to half (told)": [("light", 1.0, 0.5, 0.0), ("no clocks", 1.0, 0.0, 0.0)],
    "cortisol at double gain (told)": [("cortisol", 1.0, 2.0, -0.5), ("no clocks", 1.0, 0.0, 0.0)],
}


def ood_table(decide, n_wards: int = 20, k: int = 25, seed: int = 53) -> Dict[str, Dict[str, float]]:
    """Dose error (%) under interventions never drawn in training, told to the agent: maps with alpha 0.5, 1.5 or 2,
    and four interventions at once; the agent against the CBN's optimal policy for the same told intervention."""
    rng = np.random.default_rng(seed)
    out = {}
    cases = dict(OOD)
    four = []
    while len(four) < n_wards:
        sig = TF.draw_sigma(np.random.default_rng(rng.integers(1 << 30)), max_nodes=3)
        extra = TF.draw_sigma(np.random.default_rng(rng.integers(1 << 30)), max_nodes=3)
        nodes = {s_[0] for s_ in sig}
        sig = sig + [e for e in extra if e[0] not in nodes]
        if len(sig) >= 4:
            four.append(sig[:4])
    for name, sig in list(cases.items()) + [("four interventions at once (told)", None)]:
        ag, td = [], []
        for i in range(n_wards):
            s_ = sig if sig is not None else four[i]
            x = TF.sample_ward(k, rng, [(a, 1.0, al, be) for a, _, al, be in s_])
            x["sigma"] = [(a, 1.0, al, be) for a, _, al, be in s_]
            true = w.in_window(x["T"])
            ag.append(np.asarray(decide(x), bool) != true)
            td.append(((TF.told_posterior(x, [(a, 1.0, al, be) for a, _, al, be in s_], k) @ WIN) > 0.5) != true)
        a, t = 100 * np.mean(ag), 100 * np.mean(td)
        out[name] = {"WardPFN": round(float(a), 1), "CBN's policy": round(float(t), 1), "gap": round(float(a - t), 1)}
    return out
