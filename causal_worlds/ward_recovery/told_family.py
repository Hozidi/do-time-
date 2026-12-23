"""
The told family: Richens & Everitt's setting more fully. Each ward gets local interventions on up to three nodes at
once, each a map on that node's values, applied with a probability q; the agent is told the interventions (the maps
and q, not whether each was realised), as in R&E's Corollary 1 where the policy conditions on the shift.

Nodes and maps (world-3 SCM, time_of_day_world):
    server A, daylight s, body j     a shift by x hours (the value of an exogenous offset is set to x)
    clock 1..4                       f(c) = (alpha c + beta) mod 24 on the reading, alpha in {1, 0, -1} in training:
                                     a shift (alpha 1), a stopped clock (alpha 0), a clock running backwards (alpha -1)
    light, cortisol, temperature     f(v) = alpha v + beta on the level: a bias (alpha 1), a stuck sensor (alpha 0),
                                     an inverted sensor (alpha -1)
    no clocks, no light, no body     the input masked

Held out of training: maps with alpha = 0.5 or 1.5 (a clock running at half speed, or one and a half times too fast),
told to the agent; and four nodes at once.

The agent is given, for each of the 10 value nodes, (told, q, alpha, beta1, beta2) with beta as sin and cos of its
angle on the clock face for clocks and offsets, and (beta, 0) for levels; and q for each of the 3 masks: 53 numbers.
The reader told the interventions (told_posterior) is the optimal policy of the domain; the in-family table compares
the agent with it.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from .. import time_of_day_world as w

VALUE_NODES = ("server", "daylight", "body", "clock 1", "clock 2", "clock 3", "clock 4", "light", "cortisol",
               "temperature")
MASK_NODES = ("no clocks", "no light", "no body")
NODES = VALUE_NODES + MASK_NODES
SOURCES = VALUE_NODES[:3]
CLOCKS = VALUE_NODES[3:7]
LEVELS = VALUE_NODES[7:]
SIZES = np.arange(0.5, 11.51, 0.5)
DIM = 5 * len(VALUE_NODES) + len(MASK_NODES)
SIGMA_NONE: List = []

Intervention = Tuple[str, float, float, float]          # (node, q, alpha, beta)


def encode(sigma: List[Intervention]) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    for node, q, a, b in sigma:
        if node in MASK_NODES:
            v[5 * len(VALUE_NODES) + MASK_NODES.index(node)] = q
            continue
        i = 5 * VALUE_NODES.index(node)
        if node in LEVELS:
            v[i:i + 5] = (1.0, q, a, b, 0.0)
        else:
            ang = 2 * np.pi * b / 24.0
            v[i:i + 5] = (1.0, q, a, np.sin(ang), np.cos(ang))
    return v


def _draw_map(node: str, rng: np.random.Generator) -> Intervention:
    q = 1.0 if rng.random() < 0.7 else float(rng.uniform(0.1, 0.9))
    if node in MASK_NODES:
        return (node, q, 0.0, 0.0)
    if node in SOURCES:
        return (node, q, 1.0, float(rng.choice([-1, 1]) * rng.choice(SIZES)))
    if node in CLOCKS:
        a = float(rng.choice([1.0, 0.0, -1.0], p=[0.6, 0.2, 0.2]))
        b = float(rng.choice([-1, 1]) * rng.choice(SIZES)) if a == 1.0 else float(rng.uniform(0, 24))
        return (node, q, a, b)
    a = float(rng.choice([1.0, 0.0, -1.0], p=[0.4, 0.3, 0.3]))
    b = {1.0: float(rng.uniform(-0.5, 0.5)), 0.0: float(rng.uniform(0, 1)), -1.0: 1.0}[a]
    return (node, q, a, b)


def draw_sigma(rng: np.random.Generator, max_nodes: int = 3) -> List[Intervention]:
    m = rng.choice([0, 1, 2, 3], p=[0.2, 0.35, 0.3, 0.15])
    m = min(m, max_nodes)
    nodes = rng.choice(len(NODES), size=m, replace=False)
    return [_draw_map(NODES[i], rng) for i in nodes]


BODY_SIDE = ("body", "cortisol", "temperature")


def draw_sigma_focus(rng: np.random.Generator) -> List[Intervention]:
    """The told family with the light and the body made to matter. Half the wards are drawn as in draw_sigma. In the
    other half the clocks are masked (told, certain), and then, 60 % of the time, daylight (60 %) or the light node
    (40 %) is intervened on, with a body-side node as well 30 % of the time; otherwise a body-side node (body,
    cortisol or temperature) is intervened on, with the light also masked half the time. The weight goes to daylight
    because that is the domain where the told run's regret broke the 3-point bar."""
    if rng.random() < 0.5:
        return draw_sigma(rng)
    out = [("no clocks", 1.0, 0.0, 0.0)]
    if rng.random() < 0.6:
        out.append(_draw_map("daylight" if rng.random() < 0.6 else "light", rng))
        if rng.random() < 0.3:
            out.append(_draw_map(BODY_SIDE[int(rng.integers(3))], rng))
    else:
        if rng.random() < 0.5:
            out.append(("no light", 1.0, 0.0, 0.0))
        out.append(_draw_map(BODY_SIDE[int(rng.integers(3))], rng))
    return out


def apply(x: Dict[str, np.ndarray], sigma: List[Intervention], realised: Optional[List[bool]] = None):
    """The records with the realised interventions applied (each reading keeps its noise; maps act on the noisy
    reading). realised: which interventions happened (default: all)."""
    from ..interventions import intervene as move
    y = {k: v.copy() for k, v in x.items()}
    realised = [True] * len(sigma) if realised is None else realised
    for (node, q, a, b), r in zip(sigma, realised):          # sources first: they move readings at their source
        if r and node in SOURCES:
            y = move(y, {"server": "clocks", "daylight": "light", "body": "body"}[node],
                     [0, 1, 2, 3] if node == "server" else None, b)
    for (node, q, a, b), r in zip(sigma, realised):
        if not r or node in SOURCES:
            continue
        if node in CLOCKS:
            d = CLOCKS.index(node)
            y["clocks"][..., d] = (a * y["clocks"][..., d] + b) % 24.0
        elif node in LEVELS:
            key = {"light": "light", "cortisol": "cort", "temperature": "temp"}[node]
            y[key] = a * y[key] + b
        elif node == "no clocks":
            y["clocks"][:] = np.nan
        elif node == "no light":
            y["light"][:] = np.nan
        elif node == "no body":
            y["cort"][:], y["temp"][:] = np.nan, np.nan
    return y


def sample_ward(k: int, rng: np.random.Generator, sigma: Optional[List[Intervention]] = None, focus: bool = False):
    sigma = (draw_sigma_focus(rng) if focus else draw_sigma(rng)) if sigma is None else sigma
    realised = [bool(rng.random() < q) for _, q, _, _ in sigma]
    x = apply(w.sample(k, w.Regime("normal"), rng), sigma, realised)
    x["domain"] = np.tile(encode(sigma), (k, 1))
    return x


# ------------------------------------------------------------------------------- the reader told the interventions
def _clock_ll(y, A, a, b):
    """(n, R) readings of one clock, its source offset A and the map y = (a c + b) mod 24 on its reading c
    -> (n, G) log-likelihood. Every pre-image c on the clock face counts, round by round; the Jacobian is 1/|a|."""
    if np.isnan(y).all() or a == 0.0:
        return np.zeros((len(y), len(w.GRID)))
    z = (y - b) % 24.0
    span = int(np.ceil(abs(a))) + 1
    cands = np.stack([(z + 24.0 * m) / a for m in range(-span, span + 1)])        # (K, n, R)
    valid = (cands >= 0.0) & (cands < 24.0)
    ll = w._lnorm(w.circ(cands[:, :, None, :] - w._TG[None] - A), w.SD_CLOCK)      # (K, n, G, R)
    ll = np.where(valid[:, :, None, :], ll, -np.inf)
    return (logsumexp(ll, 0) - np.log(abs(a))).sum(-1)


def _light_ll(y, s, a, b):
    if np.isnan(y).all() or a == 0.0:
        return np.zeros((len(y), len(w.GRID)))
    v = (y - b) / a
    return w._lnorm(v[:, None, :] - w.sun(w._TG + s), w.SD_LIGHT).sum(-1) - np.log(abs(a)) * y.shape[1]


def _body_ll(c, tau, j, mc, mt):
    if np.isnan(c).all():
        return np.zeros((len(c), len(w.GRID)))
    lw = w._lnorm(w.CHRONO, w.SD_CHRONO)
    lw = lw - logsumexp(lw)
    out = []
    for o, l in zip(w.CHRONO, lw):
        ll = np.full((len(c), len(w.GRID)), l)
        for yv, (a, b), curve in ((c, mc, w.cortisol), (tau, mt, w.temperature)):
            if a != 0.0:
                ll = ll + w._lnorm((yv[:, None, :] - b) / a - curve(w._TG + o + j), w.SD_BODY).sum(-1) \
                     - np.log(abs(a)) * yv.shape[1]
        out.append(ll)
    return logsumexp(np.stack(out), 0)


def loglik(x, sigma: List[Intervention], realised: List[bool]) -> np.ndarray:
    """Each record's (n, G) log-likelihood of its readings if exactly the `realised` interventions happened."""
    on = {node: (a, b) for (node, q, a, b), r in zip(sigma, realised) if r}
    A = on["server"][1] if "server" in on else 0.0
    s = on["daylight"][1] if "daylight" in on else 0.0
    j = on["body"][1] if "body" in on else 0.0
    missing = {"no clocks": np.isnan(x["clocks"]).all(), "no light": np.isnan(x["light"]).all(),
               "no body": np.isnan(x["cort"]).all()}
    for (node, q, a, b), r in zip(sigma, realised):      # a mask is seen: its realisation must match the record
        if node in MASK_NODES and r != missing[node]:
            return np.full((len(x["T"]), len(w.GRID)), -np.inf)
    ll = sum(_clock_ll(x["clocks"][..., d], A, *on.get(f"clock {d + 1}", (1.0, 0.0))) for d in range(4))
    ll = ll + _light_ll(x["light"], s, *on.get("light", (1.0, 0.0)))
    ll = ll + _body_ll(x["cort"], x["temp"], j, on.get("cortisol", (1.0, 0.0)), on.get("temperature", (1.0, 0.0)))
    # Amendment 9: a realised stuck cue (a = 0) reads exactly its constant, so a record whose reading differs cannot
    # have it realised. Without this, a stuck intervention told with 0 < q < 1 gave the stuck branch a density of 1
    # whatever the reading (found by an outside review, 21 Dec).
    for (node, q, a, b), r in zip(sigma, realised):
        if r and a == 0.0 and (node in CLOCKS or node in LEVELS):
            if node in CLOCKS:
                y, target = x["clocks"][..., CLOCKS.index(node)], b % 24.0
            else:
                y, target = x[{"light": "light", "cortisol": "cort", "temperature": "temp"}[node]], b
            ok = np.all(np.isnan(y) | (np.abs(y - target) < 1e-6), axis=-1)
            ll = np.where(ok[:, None], ll, -np.inf)
    return ll


def told_posterior(x, sigma: List[Intervention], k: int = 25) -> np.ndarray:
    """The optimal policy of the domain: for each ward of k records, a posterior over which interventions were
    realised (from q and all the ward's records), then each record's posterior over the time now. (n, G)."""
    n = len(x["T"])
    lp = np.log(w.prior_density())[None, None]
    unsure = [i for i, (_, q, _, _) in enumerate(sigma) if 0.0 < q < 1.0]
    combos = []
    for bits in range(2 ** len(unsure)):
        r = [q >= 1.0 for _, q, _, _ in sigma]
        lpr = 0.0
        for jj, i in enumerate(unsure):
            r[i] = bool((bits >> jj) & 1)
            lpr += np.log(sigma[i][1] if r[i] else 1.0 - sigma[i][1])
        combos.append((r, lpr))
    out = []
    for w0 in range(0, n, k):
        xs = {key: v[w0:w0 + k] for key, v in x.items() if isinstance(v, np.ndarray) and len(v) == n}
        L = np.stack([loglik(xs, sigma, r) for r, _ in combos], 1) + lp          # (k, C, G)
        M = logsumexp(L, 2)
        Wt = np.nan_to_num(M.sum(0), nan=-np.inf) + np.array([lpr for _, lpr in combos])
        Wt = np.exp(Wt - logsumexp(Wt))
        post = np.exp(L - M[..., None])
        out.append(np.einsum("c,kcg->kg", Wt, np.nan_to_num(post)))
    return np.concatenate(out)


def in_family_table(decide, n_wards: int = 40, k: int = 25, seed: int = 41) -> Dict[str, Dict[str, float]]:
    # with k = 1, n_wards * 25 single records per row, so the rows hold as many records as with wards of 25
    if k == 1:
        n_wards = n_wards * 25
    """Dose error (%) by how many nodes the told interventions touch (0 to 3), the agent against the reader told the
    interventions, on the same wards."""
    rng = np.random.default_rng(seed)
    win = w.in_window(w.GRID).astype(float)
    out = {}
    for m in (0, 1, 2, 3):
        ag, td = [], []
        for _ in range(n_wards):
            sig = draw_sigma(np.random.default_rng(rng.integers(1 << 30)), max_nodes=3)
            while len(sig) != m:
                sig = draw_sigma(np.random.default_rng(rng.integers(1 << 30)), max_nodes=3)
            x = sample_ward(k, rng, sig)
            true = w.in_window(x["T"])
            ag.append(np.asarray(decide(x)) != true)
            td.append(((told_posterior(x, sig, k) @ win) > 0.5) != true)
        a, t = 100 * np.mean(ag), 100 * np.mean(td)
        out[f"{m} nodes"] = {"WardPFN": round(float(a), 1), "told": round(float(t), 1), "gap": round(float(a - t), 1)}
    return out


def sample_singles(n: int, rng: np.random.Generator, focus: bool = False):
    """n records, each with its own told interventions (wards of one record), drawn in one batch for speed."""
    x = w.sample(n, w.Regime("normal"), rng)
    rows = []
    for i in range(n):
        sig = draw_sigma_focus(rng) if focus else draw_sigma(rng)
        realised = [bool(rng.random() < q) for _, q, _, _ in sig]
        xi = apply({k: v[i:i + 1] for k, v in x.items()}, sig, realised)
        xi["domain"] = encode(sig)[None]
        rows.append(xi)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def focus_table(decide, k: int = 25, n_wards: int = 40, seed: int = 61) -> Dict[str, Dict[str, float]]:
    """Dose error (%) where the light and the body carry the decision: the clocks masked with a daylight or light
    intervention, and the clocks masked with a body, cortisol or temperature intervention; the agent against the
    reader told the interventions."""
    rng = np.random.default_rng(seed)
    win = w.in_window(w.GRID).astype(float)
    out = {}
    for name, nodes in (("no clocks, daylight or light intervened", ("daylight", "light")),
                        ("no clocks, body, cortisol or temperature intervened", BODY_SIDE)):
        ag, td = [], []
        for _ in range(n_wards * (25 // k) if k < 25 else n_wards):
            node = nodes[int(rng.integers(len(nodes)))]
            mp = _draw_map(node, rng)
            sig = [("no clocks", 1.0, 0.0, 0.0), (mp[0], 1.0, mp[2], mp[3])]
            x = sample_ward(k, rng, sig)
            true = w.in_window(x["T"])
            ag.append(np.asarray(decide(x)) != true)
            td.append(((told_posterior(x, sig, k) @ win) > 0.5) != true)
        a, t = 100 * np.mean(np.concatenate(ag)), 100 * np.mean(np.concatenate(td))
        out[name] = {"WardPFN": round(float(a), 1), "told": round(float(t), 1), "gap": round(float(a - t), 1)}
    return out
