"""Small helpers of the recovery procedure: records placed near a dose-window edge, single interventions on them, and
the information the light carries about the hour."""
from __future__ import annotations

from typing import Dict

import numpy as np

from .. import time_of_day_world as w
from ..interventions import intervene as move

K = 25


EDGES = np.array([t + h for t in w.TARGETS for h in (-w.HALF, w.HALF)])     # the six window edges


SPAN, MOVED = 0.7, 0.15


def base(wards: int = 8, seed: int = 777):
    rng = np.random.default_rng(seed)
    x = w.sample(wards * K, w.Regime("normal"), rng)
    e = EDGES[rng.integers(0, len(EDGES), len(x["T"]))]
    return x, (e + rng.uniform(-0.2, 0.2, len(x["T"]))) % 24.0, e


def aliased(edge, x):
    """Records whose edge, moved by x hours, lands on another window edge (within 0.3 h): there an agent that follows
    the break and one that ignores it switch at the same point, so the decision cannot tell them apart. Only the
    4 h breaks alias (16:15 and 20:15, 17:45 and 21:45 are 4 h apart); these records are left out of moved(N, x)."""
    gap = (edge[:, None] + x - EDGES[None, :] + 12.0) % 24.0 - 12.0
    return (np.abs(gap) < 0.3).any(1)


GROUPS = {"morning": (7.25, 8.75), "afternoon": (16.25, 17.75), "evening": (20.25, 21.75)}


def intervene(x: Dict[str, np.ndarray], kind: str, shift: float = 0.0) -> Dict[str, np.ndarray]:
    """The records with one local intervention: a source or a single cue moved as if the time were `shift` hours later
    for it (each reading keeps its own noise), or an input masked."""
    if kind == "none":
        return {k: v.copy() for k, v in x.items()}
    if kind == "server":
        return move(x, "clocks", [0, 1, 2, 3], shift)
    if kind == "daylight":
        return move(x, "light", None, shift)
    if kind == "body":
        return move(x, "body", None, shift)
    if kind.startswith("clock "):
        return move(x, "clocks", [int(kind[-1]) - 1], shift)
    if kind == "cortisol":
        return move(x, "cort", None, shift)
    if kind == "temperature":
        return move(x, "temp", None, shift)
    y = {k: v.copy() for k, v in x.items()}
    if kind == "no clocks":
        y["clocks"][:] = np.nan
    elif kind == "no light":
        y["light"][:] = np.nan
    elif kind == "no body":
        y["cort"][:], y["temp"][:] = np.nan, np.nan
    return y


def _light_info(t, sd=w.SD_LIGHT):
    """Fisher information about T from the light over the record's rounds (true times t, shape (R,))."""
    tt = t % 24.0
    slope = np.where((tt > 6) & (tt < 18), -(np.pi / 12) * np.sin(np.pi * (tt - 12) / 12), 0.0)
    return float((slope ** 2).sum() / sd ** 2)
