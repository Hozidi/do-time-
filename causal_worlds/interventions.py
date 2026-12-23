"""
Moving a clock, or moving time.

`intervene` takes simulated records and moves one cue, or one whole source, as if the time were `delta` hours later for
it alone. Every reading keeps its own noise. Moving only the four clocks is the paper's "server offset"; moving the
clocks, the light and the body together is "a later hour" (Section 2.2).

`follow_rates` counts how often a policy's decision follows the moved cue (the paired test of Section 2.4).
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import time_of_day_world as w

PROBES = {   # what is moved, by delta hours of time: one cue, or a whole source
    "clock A alone": ("clocks", [0]), "clock B alone": ("clocks", [1]), "clock C alone": ("clocks", [2]),
    "clock D alone": ("clocks", [3]), "all four clocks (the server)": ("clocks", [0, 1, 2, 3]),
    "sensor 1 (window light)": ("light", None), "sensor 2 (cortisol) alone": ("cort", None),
    "sensor 3 (temperature) alone": ("temp", None), "sensors 2 and 3 (the body clock)": ("body", None),
}


DELTAS = (-6.0, -4.5, -3.0, -1.5, 1.5, 3.0, 4.5, 6.0)


def intervene(x: Dict[str, np.ndarray], what: str, idx, delta: float) -> Dict[str, np.ndarray]:
    """A copy of the records with one cue or source moved as if the time were `delta` hours later for it alone.
    Each reading keeps its own noise: the new value is the noise-free curve at the moved time plus the old residual."""
    y = {k: v.copy() for k, v in x.items()}
    t = x["T"][:, None] - w.LAG[None]
    if what == "clocks":
        y["clocks"][..., idx] = (y["clocks"][..., idx] + delta) % 24.0
    if what == "light":
        y["light"] = w.sun(t + delta) + (x["light"] - w.sun(t))
    ph = t + x["chrono"][:, None]
    if what in ("cort", "body"):
        y["cort"] = w.cortisol(ph + delta) + (x["cort"] - w.cortisol(ph))
    if what in ("temp", "body"):
        pt = t + x.get("chrono_t", x["chrono"])[:, None]
        y["temp"] = w.temperature(pt + delta) + (x["temp"] - w.temperature(pt))
    return y


def follow_rates(decide: Callable[[Dict], np.ndarray], x: Dict[str, np.ndarray], probe: str) -> Dict[str, float]:
    """For one probe and every delta: among the records the agent answers correctly as they are, and where the
    true time and the moved time call for different answers, the share whose answer the intervention flips to the
    moved time's answer (1: it follows the moved cue or source completely; 0: it ignores it). Counting only records
    it already got right keeps an agent that ignores the cue at 0 rather than at its error rate."""
    what, idx = PROBES[probe]
    true = w.in_window(x["T"])
    right = decide(x) == true
    out = {}
    for d in DELTAS:
        y = intervene(x, what, idx, d)
        moved = w.in_window(x["T"] + d)
        m = (moved != true) & right
        out[f"{d:+g}"] = float(np.mean(decide(y)[m] == moved[m])) if m.any() else float("nan")
    return out
