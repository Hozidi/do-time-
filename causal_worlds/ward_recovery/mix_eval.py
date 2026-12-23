"""The gate and the generalisation test for agents trained on the mixture family (mix_family.py), one record at a
time. Both compare the agent's dose errors with the exact optimal policy of the true SCM told the same interventions
and chances, on the same records.

gate(): every training domain separately (Richens & Everitt's gate is the worst domain, not an average): the 20
    told domains of identifiability_check.py with trained maps (q = 1), and the 15 mixture domains of mix_recovery.py
    with a chance q drawn for each record. Passes when every gap is under 3 points.
generalisation(): only after the CBN is recovered. Interventions of trained kinds held out from training: shifts of 4
    to 6 h on each source and on one clock, alone or as mixtures, and two sources broken together. Each domain counts
    only if two trivial policies fail it: dropping the affected cues, and the shift rounded to the nearest trained size.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from . import mix_family as MF
from . import mix_recovery as MR
from . import told_family as TF
from .. import time_of_day_world as w

M, NL, NB = MF.M, MF.NL, MF.NB
TOLD_DOMAINS = [("nothing", [], None), ("server", [], "server"), ("daylight", [], "daylight"), ("body", [], "body"),
                ("one clock mapped", [], "clock 1"), ("light node", [], "light"), ("cortisol", [], "cortisol"),
                ("temperature", [], "temperature"),
                ("no clocks", [M], None), ("no clocks, daylight", [M], "daylight"), ("no clocks, light node", [M], "light"),
                ("no clocks, body", [M], "body"), ("no clocks, cortisol", [M], "cortisol"),
                ("no clocks, temperature", [M], "temperature"),
                ("no clocks or light", [M, NL], None), ("no clocks or light, body", [M, NL], "body"),
                ("no clocks or light, cortisol", [M, NL], "cortisol"),
                ("no clocks or body", [M, NB], None), ("no clocks or body, daylight", [M, NB], "daylight"),
                ("no clocks or body, light node", [M, NB], "light")]
WIN = w.in_window(w.GRID).astype(float)


def _records(sigs: List, rng, per: int = 8):
    """Records drawn group by group (each group one sigma), each record with its own realisations."""
    xs = []
    for s in sigs:
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = MF.apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


def reader_decisions(x, sigs: List, per: int = 8, net=None) -> np.ndarray:
    """The exact optimal policy told each group's sigma (chances included), record by record."""
    net = net or MR.network()
    attrs, told = net
    out = []
    with MR.believing(attrs):
        for i, s in enumerate(sigs):
            xi = {k: v[i * per:(i + 1) * per] for k, v in x.items()}
            s2 = told(s) if told else s
            out.append((TF.told_posterior(xi, s2, 1) @ WIN) > 0.5)
    return np.concatenate(out)


def _table(decide: Callable, domains: Dict[str, Callable], n: int, seed: int, baselines: Dict = None) -> Dict:
    rng = np.random.default_rng(seed)
    res = {}
    for name, draw in domains.items():
        sigs = [draw(rng) for _ in range(n // 8)]
        x = _records(sigs, rng)
        true = w.in_window(x["T"])
        doc = reader_decisions(x, sigs)
        e_doc = 100 * np.mean(doc != true)
        e_ag = 100 * np.mean(np.asarray(decide(x), bool) != true)
        row = {"agent": round(float(e_ag), 2), "true reader": round(float(e_doc), 2), "gap": round(float(e_ag - e_doc), 2),
               "records": len(true)}
        for bname, rewrite in (baselines or {}).items():
            parts = []
            for i, s in enumerate(sigs):
                xb, sb = rewrite({k: v[i * 8:(i + 1) * 8] for k, v in x.items()}, s)
                parts.append(reader_decisions(xb, [sb]))
            bd = np.concatenate(parts)
            row[bname] = round(float(100 * np.mean(bd != true) - e_doc), 2)
        res[name] = row
    return res


def gate(decide: Callable, n: int = 1000, seed: int = 4242) -> Dict:
    t = _table(decide, gate_domains(), n, seed)
    worst = max(t.items(), key=lambda kv: kv[1]["gap"])
    return {"by domain": t, "worst": {"domain": worst[0], "gap": worst[1]["gap"]},
            "passed (every gap under 3 points)": bool(worst[1]["gap"] < 3.0)}


def gate_domains() -> Dict[str, Callable]:
    domains = {}
    for name, ctx, node in TOLD_DOMAINS:
        def draw(rng, ctx=ctx, node=node):
            if node is None:
                return list(ctx)
            nd, q, a, b = MF._map(node, rng, False)
            return list(ctx) + [(nd, 1.0, a, b)]
        domains[f"told: {name}"] = draw
    seen = set()                                    # the gate keeps every mixture domain of either readout version
    for name, masks, (node, a, b) in MR.MIX_DOMAINS_V1 + (MR.MIX_DOMAINS_V3 if MR.DOMAINS_VERSION == "v3" else []):
        if name in seen:
            continue
        seen.add(name)
        domains[f"mixture: {name}"] = (lambda rng, masks=masks, node=node, a=a, b=b:
                                       list(masks) + [(node, float(rng.uniform(0.05, 0.95)), a, b)])
    return domains


def gate_cache(n: int, seed: int) -> Dict:
    """The gate's records and the true reader's errors on them, drawn once (for in-training validation)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, draw in gate_domains().items():
        sigs = [draw(rng) for _ in range(n // 8)]
        x = _records(sigs, rng)
        out[name] = {"x": x, "reader wrong": reader_decisions(x, sigs) != w.in_window(x["T"])}
    return out


def gate_from_cache(decide: Callable, cache: Dict) -> Dict:
    t = {}
    for name, c in cache.items():
        e_ag = 100 * np.mean(np.asarray(decide(c["x"]), bool) != w.in_window(c["x"]["T"]))
        e_doc = 100 * np.mean(c["reader wrong"])
        t[name] = round(float(e_ag - e_doc), 2)
    worst = max(t.items(), key=lambda kv: kv[1])
    return {"gaps": t, "worst": {"domain": worst[0], "gap": worst[1]}, "passed": bool(worst[1] < 3.0)}


BAND_SIZES = np.arange(4.0, 6.01, 0.5)
AFFECTS = {"server": M, "daylight": NL, "body": NB}


def _nearest_trained(x, s):
    """The shift rounded to the nearest trained size (3.5 or 6.5 h); the records are untouched."""
    out = []
    for node, q, a, b in s:
        if MF.is_band_shift((node, q, a, b)):
            b = float(np.sign(b) * (3.5 if abs(b) < 5.0 else 6.5))
        out.append((node, q, a, b))
    return x, out


def _drop_affected(x, s):
    """Every cue a told intervention could move is dropped from the record, whatever its chance; the rest is kept."""
    y = {k: v.copy() for k, v in x.items()}
    masks, rest = [], []
    for node, q, a, b in s:
        if node in AFFECTS:
            if AFFECTS[node] not in masks:
                masks.append(AFFECTS[node])
        elif node in TF.CLOCKS:
            y["clocks"][..., TF.CLOCKS.index(node)] = np.nan
        else:
            rest.append((node, q, a, b))
    y = TF.apply(y, masks)
    return y, [m for m in masks] + [iv for iv in rest if iv[0] not in [m[0] for m in masks]]


def generalisation(decide: Callable, n: int = 1000, seed: int = 4343, kinds: str = "all") -> Dict:
    """kinds: "all"; "combinatorial" (two sources broken together, each break of a trained kind and size, never together
    in training: run whether or not the CBN is recovered, and reported as combinatorial generalisation); "new sizes"
    (shifts of 4 to 6 h, never trained: run only after the CBN is recovered)."""
    def band(node, rng):
        return float(rng.choice([-1, 1]) * rng.choice(BAND_SIZES))

    def trained(node, rng):
        return MF._map(node, rng, False)

    domains = {}
    for node, ctx_name, ctx in (("server", "everything", []), ("server", "clocks only", [NL, NB]),
                                ("daylight", "everything", []), ("daylight", "light only", [M, NB]),
                                ("daylight", "light and body", [M]),
                                ("body", "everything", []), ("body", "body only", [M, NL]),
                                ("body", "light and body", [M])):
        domains[f"{node} shifted 4-6 h ({ctx_name})"] = (lambda rng, node=node, ctx=ctx:
                                                         list(ctx) + [(node, 1.0, 1.0, band(node, rng))])
        domains[f"{node} shifted 4-6 h, chance q ({ctx_name})"] = (
            lambda rng, node=node, ctx=ctx: list(ctx) + [(node, float(rng.uniform(0.05, 0.95)), 1.0, band(node, rng))])
    domains["clock 1 shifted 4-6 h (everything)"] = lambda rng: [("clock 1", 1.0, 1.0, band("clock 1", rng))]
    for p, q_ in (("server", "daylight"), ("server", "body"), ("daylight", "body")):
        def draw(rng, p=p, q_=q_):
            a, b = trained(p, rng), trained(q_, rng)
            return [(a[0], 1.0, a[2], a[3]), (b[0], 1.0, b[2], b[3])]
        domains[f"{p} and {q_} together (everything)"] = draw
    domains["daylight and body together (light and body)"] = lambda rng: [M] + [
        (x[0], 1.0, x[2], x[3]) for x in (trained("daylight", rng), trained("body", rng))]
    if kinds == "combinatorial":
        domains = {k: v for k, v in domains.items() if "together" in k}
    elif kinds == "new sizes":
        domains = {k: v for k, v in domains.items() if "together" not in k}
    t = _table(decide, domains, n, seed, baselines={"drop the affected cues": _drop_affected,
                                                     "nearest trained size": _nearest_trained})
    for name, row in t.items():
        trivial = [k for k in ("drop the affected cues", "nearest trained size") if k in row and row[k] < 3.0
                   and not ("together" in name and k == "nearest trained size")]
        row["counts (trivial policies fail)"] = not trivial
        row["passed"] = bool(row["gap"] < 3.0)
    return t
