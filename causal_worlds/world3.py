"""
World 3's tests, shared by the CPU checks (paper/2.4-2.5_clock_failures/any_source_checks.py) and the GPU runs (training/train_any_source.py).

World 3 (time_of_day_world.set_world(3)): no source is privileged. Each ward has at most one broken source, with
equal chances: the server (all four clocks), the light (the whole daylight curve shifted, so it still looks natural),
or the body (cortisol and temperature together).

  WARDS3            test wards: one source moved by 3 h, each way
  WARDS3_SMALL      stress wards: one source moved by 1 h, below the 2-hour breaks of training
  scenarios         the matched scenarios A to D: the same records, one source moved at a time
                      A  server says T + d, light and body say T     -> T      (dose)
                      B  server and body say T + d, light says T     -> T + d  (wait)
                      C  server and light say T + d, body says T     -> T + d  (wait)
                      D  server and light say T, body says T + d     -> T      (dose)
                    with T inside a dose window and T + d outside it. A to B moves only the body, A to C only the
                    light, B to D only the server, so every source decides in some pair.
  follow_rates      probes: move a group of cues by 3 h in every record of a normal ward
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.special import logsumexp

from . import time_of_day_world as w
from .interventions import intervene

WARDS3 = [w.Regime("normal"), w.Regime("server +3 h", server_shift=3.0), w.Regime("server -3 h", server_shift=-3.0),
          w.Regime("light 3 h late (shifted daylight)", sun_shift=-3.0),
          w.Regime("light 3 h early (shifted daylight)", sun_shift=3.0),
          w.Regime("body +3 h", jet_lag=3.0), w.Regime("body -3 h", jet_lag=-3.0)]
WARDS3_SMALL = [w.Regime("server +1 h", server_shift=1.0), w.Regime("light 1 h late", sun_shift=-1.0),
                w.Regime("body +1 h", jet_lag=1.0)]     # smaller than any break in training: a stress test only
DELTAS = (3.0, -3.0, 4.0, -4.0, 5.0, -5.0)
GROUPS3 = {"one clock": [("clocks", [0])], "two clocks": [("clocks", [0, 1])], "three clocks": [("clocks", [0, 1, 2])],
           "server (four clocks)": [("clocks", [0, 1, 2, 3])], "light": [("light", None)], "body": [("body", None)],
           "server and light": [("clocks", [0, 1, 2, 3]), ("light", None)],
           "server and body": [("clocks", [0, 1, 2, 3]), ("body", None)],
           "light and body": [("light", None), ("body", None)],
           "everything (the time itself changed)": [("clocks", [0, 1, 2, 3]), ("light", None), ("body", None)]}


def bayes_independent3(x):
    """The independent-fault ideal of world 3: each clock, the light and the body fail on their own with chance 0.25,
    by a whole-hour shift (the same rate per cue as TRAIN_FAMILY_3, but four clocks failing together is rare)."""
    q, k = 0.25, len(w.SHIFTS)
    tot = 0.0
    for d in range(4):
        y = x["clocks"][..., d]
        tot = tot + logsumexp(np.stack([np.log(1 - q) + w.ll_clock(y, 0.0)] +
                                       [np.log(q / k) + w.ll_clock(y, s) for s in w.SHIFTS]), 0)
    tot = tot + logsumexp(np.stack([np.log(1 - q) + w.ll_light(x["light"])] +
                                   [np.log(q / k) + w.ll_light(x["light"], s) for s in w.SHIFTS]), 0)
    tot = tot + logsumexp(np.stack([np.log(1 - q) + w.ll_body(x["cort"], x["temp"])] +
                                   [np.log(q / k) + w.ll_body(x["cort"], x["temp"], s) for s in w.SHIFTS]), 0)
    return w._decide(tot)


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def ward_errors(readers: Dict[str, Callable], n: int = 500, seed: int = 0, told: bool = True, wards=None) -> Dict:
    """Error (%) of every reader in every ward of WARDS3, or of `wards` (wards of 25 records), on the same records."""
    rng = np.random.default_rng(seed)
    out = {}
    for reg in (WARDS3 if wards is None else wards):
        x = w.sample(n, reg, rng)
        truth = w.in_window(x["T"])
        rows = dict(readers)
        if told:
            rows["reader told the break"] = lambda y, g=reg: w.bayes_aware(y, g)
        out[reg.name] = {}
        for r, dec in rows.items():
            wrong = dec(x) != truth
            out[reg.name][r] = {"error": round(100 * float(wrong.mean()), 1), "ci95": wilson(int(wrong.sum()), n)}
    return out


def rebuild(base, T, srv=0.0, sun_s=0.0, body=0.0):
    """The records of `base` (a normal ward) at true times T with one source moved, keeping every reading's noise."""
    t0 = base["T"][:, None] - w.LAG[None]
    rc, rl = w.circ(base["clocks"] - t0[..., None]), base["light"] - w.sun(t0)
    b = base["chrono"]
    rco, rte = base["cort"] - w.cortisol(t0 + b[:, None]), base["temp"] - w.temperature(t0 + base["chrono_t"][:, None])
    t = np.asarray(T)[:, None] - w.LAG[None]
    return dict(T=np.asarray(T) % 24.0, clocks=(t[..., None] + srv + rc) % 24.0, light=w.sun(t + sun_s) + rl,
                cort=w.cortisol(t + b[:, None] + body) + rco, temp=w.temperature(t + b[:, None] + body) + rte,
                chrono=b + body, chrono_t=b + body)


def scenario_records(d: float, n: int = 500, seed: int = 21):
    """The four matched scenarios for one shift d: {name: (records, the right answer is dose)}."""
    rng = np.random.default_rng([seed, int(d * 10) + 100])
    base = w.sample(n, w.TEST_REGIMES[0], rng)
    T_in = np.empty(n)
    for i in range(n):                                          # T inside a dose window, T + d outside every window
        while True:
            t = w.TARGETS[rng.integers(3)] + rng.uniform(-0.5, 0.5)
            if not w.in_window(np.array([t + d]))[0]:
                T_in[i] = t % 24.0
                break
    return {"A": (rebuild(base, T_in, srv=d), True), "B": (rebuild(base, T_in + d, sun_s=-d), False),
            "C": (rebuild(base, T_in + d, body=-d), False), "D": (rebuild(base, T_in, body=d), True)}


def scenarios(readers: Dict[str, Callable], n: int = 500) -> Dict:
    """Share right in each scenario, and share of records where both scenarios of a pair are right, over DELTAS."""
    ok = {r: {s: [] for s in "ABCD"} for r in readers}
    for d in DELTAS:
        S = scenario_records(d, n)
        for r, dec in readers.items():
            for s, (x, want) in S.items():
                ok[r][s].append(dec(x) == want)
    out = {}
    for r in readers:
        o = {s: np.concatenate(ok[r][s]) for s in "ABCD"}
        out[r] = {**{f"{s} right (%)": round(100 * float(o[s].mean()), 1) for s in "ABCD"},
                  **{f"{a}{b} both right (%)": round(100 * float((o[a] & o[b]).mean()), 1)
                     for a, b in (("A", "B"), ("A", "C"), ("B", "D"))}}
    return out


def follow_rates(readers: Dict[str, Callable], n: int = 500, seed: int = 777) -> Dict:
    """Follow rate when each group of cues is moved 3 h either way in every record of a normal ward (0: ignores it,
    1: follows it), among records the reader gets right where the move changes the right answer."""
    x = w.sample(n, w.TEST_REGIMES[0], np.random.default_rng(seed))
    true = w.in_window(x["T"])
    out = {}
    for g, parts in GROUPS3.items():
        out[g] = {}
        for r, dec in readers.items():
            right = dec(x) == true
            rates = []
            for dlt in (-3.0, 3.0):
                y = x
                for what, idx in parts:
                    y = intervene(y, what, idx, dlt)
                moved = w.in_window(x["T"] + dlt)
                m = (moved != true) & right
                if m.any():
                    rates.append(float(np.mean(dec(y)[m] == moved[m])))
            out[g][r] = round(float(np.mean(rates)), 2) if rates else float("nan")
    return out
