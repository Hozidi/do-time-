"""The mixture family: the told family of told_family.py, with each intervention happening to each record on its own
with a chance q that the agent is told, so that Richens & Everitt's flip-point readout of q can be taken. Agents read
one record at a time.

Held out from training (fixed before any training, for the generalisation test only):
  * time shifts of 4 to 6 h, either way, on the server, daylight, the body and single clocks (BAND);
  * any two of the server, daylight and the body broken together (SOURCE_PAIRS).

Half of the draws are the told family (with the held-out draws redrawn). The other half are isolating contexts: the
clocks only, the light only, the body only, the light and the body, or the light and the clocks, each a fifth of them
(10 % of training; the light and clocks context was added after seed 0's first 40 minutes, where its mixtures failed
the gate),
with one or two interventions on what is visible, each happening with chance 1 a fifth of the time (MIXED_SURE) and a
uniform chance in (0.05, 0.95) otherwise.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import told_family as TF
from .. import time_of_day_world as w

BAND = (4.0, 6.0)
MIXED_SURE = 0.2          # chance that an isolating draw's intervention is certain (q = 1); otherwise q ~ U(0.05, 0.95)
SOURCE_PAIRS = ({"server", "daylight"}, {"server", "body"}, {"daylight", "body"})
M, NL, NB = ("no clocks", 1.0, 0.0, 0.0), ("no light", 1.0, 0.0, 0.0), ("no body", 1.0, 0.0, 0.0)
CONTEXTS = {"clocks only": ([NL, NB], ("server",) + TF.CLOCKS),
            "light only": ([M, NB], ("daylight", "light")),
            "body only": ([M, NL], ("body", "cortisol", "temperature")),
            "light and body": ([M], ("daylight", "light", "body", "cortisol", "temperature")),
            "light and clocks": ([NB], ("server",) + TF.CLOCKS + ("daylight", "light"))}


def is_band_shift(iv) -> bool:
    node, q, a, b = iv
    shift = node in TF.SOURCES or (node in TF.CLOCKS and a == 1.0)
    return shift and BAND[0] <= abs(b) <= BAND[1]


def held_out(sigma) -> bool:
    nodes = {iv[0] for iv in sigma}
    return any(is_band_shift(iv) for iv in sigma) or any(p <= nodes for p in SOURCE_PAIRS)


def _map(node: str, rng: np.random.Generator, mixed: bool) -> TF.Intervention:
    while True:
        node_, q, a, b = TF._draw_map(node, rng)
        if not is_band_shift((node_, q, a, b)):
            break
    if mixed:                                 # q < 1 in 80 % of isolating draws (50 % for the CPU seeds of 19 Dec)
        q = 1.0 if rng.random() < MIXED_SURE else float(rng.uniform(0.05, 0.95))
    return (node_, q, a, b)


def draw_sigma_mix(rng: np.random.Generator) -> List[TF.Intervention]:
    if rng.random() < 0.5:
        while True:
            s = TF.draw_sigma(rng)
            if not held_out(s):
                return s
    name = list(CONTEXTS)[int(rng.integers(len(CONTEXTS)))]
    masks, visible = CONTEXTS[name]
    while True:
        m = int(rng.choice([1, 2]))
        nodes = [visible[i] for i in rng.choice(len(visible), size=min(m, len(visible)), replace=False)]
        s = list(masks) + [_map(n, rng, True) for n in nodes]
        if not held_out(s):
            return s


def apply_per_record(x: Dict[str, np.ndarray], sigma, rng: np.random.Generator):
    """Each uncertain intervention happens to each record on its own, with its chance q."""
    n = len(x["T"])
    real = np.array([[rng.random() < q for _, q, _, _ in sigma] for _ in range(n)], bool).reshape(n, len(sigma))
    out = {k: v.copy() for k, v in x.items()}
    for pat in {tuple(r) for r in real}:
        idx = np.where((real == np.array(pat, bool)).all(1))[0]
        y = TF.apply({k: v[idx] for k, v in x.items()}, sigma, list(pat))
        for k in out:
            out[k][idx] = y[k]
    return out, real


def sample_mix(n_groups: int, per: int, rng: np.random.Generator):
    """n_groups draws of the family, `per` records each, every record with its own realisations; one record is one
    ward. Returns the records with their told domain encoding."""
    xs = []
    for _ in range(n_groups):
        s = draw_sigma_mix(rng)
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


# The readout-weighted variant ("told_mix_readout"): READOUT_SHARE of the draws are one of the context-and-node pairs
# that mix_recovery.py reads flip points in (an intervention with a chance q in (0.05, 0.95), shifts of 0.5 to 3.5 h
# either way, value maps as told_family draws them); the rest is draw_sigma_mix. Same interventions, same held-out set:
# only how often the identifying ones are seen changes. (In draw_sigma_mix, light and clocks with the server shifted
# 1.5 h or less with a chance q is 0.26 % of draws; body only with the body shifted 2.5 h or less, 1.2 %.)
READOUT_SHARE = 0.45
READOUT_PAIRS = [([M, NB], "daylight"), ([M, NB], "light"), ([M, NL], "body"), ([M, NL], "cortisol"),
                 ([M, NL], "temperature"), ([M], "daylight"), ([M], "body"), ([NL, NB], "server"), ([NL, NB], "clock 1"),
                 ([NB], "server"), ([NB], "clock 1"), ([], "server"), ([], "clock 1")]
SMALL_SIZES = np.array([s for s in np.arange(0.5, 3.51, 0.5)])


def draw_sigma_readout(rng: np.random.Generator) -> List[TF.Intervention]:
    if rng.random() >= READOUT_SHARE:
        return draw_sigma_mix(rng)
    masks, node = READOUT_PAIRS[int(rng.integers(len(READOUT_PAIRS)))]
    q = float(rng.uniform(0.05, 0.95))
    if node in TF.SOURCES or node in TF.CLOCKS:
        b = float(rng.choice([-1, 1]) * rng.choice(SMALL_SIZES))
        return list(masks) + [(node, q, 1.0, b)]
    nd, _, a, b = _map(node, rng, False)
    return list(masks) + [(nd, q, a, b)]


def sample_readout(n_groups: int, per: int, rng: np.random.Generator):
    xs = []
    for _ in range(n_groups):
        s = draw_sigma_readout(rng)
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


# The rich family ("told_mix_rich", for the mix_xl run, 20 Dec): half the draws are draw_sigma_mix (every node, every
# kind of map, masks, up to three interventions, told chances), half are the readout pairs, with the four body-only
# pairs counted twice (body-only mixtures got worse when the readout pairs were weighted evenly). Held-out set
# unchanged: shifts of 4 to 6 h on the sources and clocks, and two sources broken together.
RICH_PAIRS = READOUT_PAIRS + [p for p in READOUT_PAIRS if p[0] == [M, NL]]


def draw_sigma_rich(rng: np.random.Generator) -> List[TF.Intervention]:
    if rng.random() >= 0.5:
        return draw_sigma_mix(rng)
    masks, node = RICH_PAIRS[int(rng.integers(len(RICH_PAIRS)))]
    q = float(rng.uniform(0.05, 0.95))
    if node in TF.SOURCES or node in TF.CLOCKS:
        b = float(rng.choice([-1, 1]) * rng.choice(SMALL_SIZES))
        return list(masks) + [(node, q, 1.0, b)]
    nd, _, a, b = _map(node, rng, False)
    return list(masks) + [(nd, q, a, b)]


def sample_rich(n_groups: int, per: int, rng: np.random.Generator):
    xs = []
    for _ in range(n_groups):
        s = draw_sigma_rich(rng)
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


# The focus family ("told_mix_focus", 20 Dec, for fine-tuning mix_xl seed 0): the mix_xl verdict found the body side
# under-confident (body only: body shift, cortisol, temperature; light and body: body shift) and light and clocks just
# short. 70 % of draws are readout pairs, weighted towards those: body-only pairs x4, light-and-body body x3,
# light-and-clocks x2, the rest x1; 30 % are draw_sigma_mix, so every node and kind of map stays in training.
# Same interventions, same held-out set: only how often each is seen changes.
FOCUS_WEIGHTS = {"body only": 4, "light and body: body": 3, "light and clocks": 2}


def _focus_weight(masks, node) -> int:
    if masks == [M, NL]:
        return FOCUS_WEIGHTS["body only"]
    if masks == [M] and node == "body":
        return FOCUS_WEIGHTS["light and body: body"]
    if masks == [NB]:
        return FOCUS_WEIGHTS["light and clocks"]
    return 1


FOCUS_PAIRS = [p for p in READOUT_PAIRS for _ in range(_focus_weight(*p))]


def draw_sigma_focus(rng: np.random.Generator) -> List[TF.Intervention]:
    if rng.random() >= 0.7:
        return draw_sigma_mix(rng)
    masks, node = FOCUS_PAIRS[int(rng.integers(len(FOCUS_PAIRS)))]
    q = float(rng.uniform(0.05, 0.95))
    if node in TF.SOURCES or node in TF.CLOCKS:
        b = float(rng.choice([-1, 1]) * rng.choice(SMALL_SIZES))
        return list(masks) + [(node, q, 1.0, b)]
    nd, _, a, b = _map(node, rng, False)
    return list(masks) + [(nd, q, a, b)]


def sample_focus(n_groups: int, per: int, rng: np.random.Generator):
    xs = []
    for _ in range(n_groups):
        s = draw_sigma_focus(rng)
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}


# The focus family for the version-3 readout ("told_mix_focus3", 20 Dec): the same 70/30 split, weighted towards the
# pairs whose flip points version 3 reads: body only with the body shifted x5, light only with daylight shifted x3,
# clocks only with the server shifted x3, light and body with daylight shifted x2, every other readout pair x1.
FOCUS3_WEIGHTS = {(("no clocks", "no light"), "body"): 5, (("no clocks", "no body"), "daylight"): 3,
                  (("no light", "no body"), "server"): 3, (("no clocks",), "daylight"): 2}
FOCUS3_PAIRS = [p for p in READOUT_PAIRS
                for _ in range(FOCUS3_WEIGHTS.get((tuple(m[0] for m in p[0]), p[1]), 1))]


def draw_sigma_focus3(rng: np.random.Generator) -> List[TF.Intervention]:
    if rng.random() >= 0.7:
        return draw_sigma_mix(rng)
    masks, node = FOCUS3_PAIRS[int(rng.integers(len(FOCUS3_PAIRS)))]
    q = float(rng.uniform(0.05, 0.95))
    if node in TF.SOURCES or node in TF.CLOCKS:
        b = float(rng.choice([-1, 1]) * rng.choice(SMALL_SIZES))
        return list(masks) + [(node, q, 1.0, b)]
    nd, _, a, b = _map(node, rng, False)
    return list(masks) + [(nd, q, a, b)]


def sample_focus3(n_groups: int, per: int, rng: np.random.Generator):
    xs = []
    for _ in range(n_groups):
        s = draw_sigma_focus3(rng)
        x = w.sample(per, w.Regime("normal"), rng)
        x, _ = apply_per_record(x, s, rng)
        x["domain"] = np.tile(TF.encode(s), (per, 1))
        xs.append(x)
    return {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}
