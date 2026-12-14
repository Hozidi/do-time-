"""
Latent-time world for Learning Causal Worlds.

Time is a hidden variable. Three events happen in causal order, A -> B -> C, separated by delays with
positive mean. Each event is stamped by its own fallible clock. An optional "sun" reads the time of C sharply.
The agent never sees time. It must act at a fixed offset from the hidden time of event B.

    tA ~ N(0, 1)                      (when A happened, persistent per episode)
    dAB = 1 + N(0, 0.5^2)             (delay A -> B)
    tB  = tA + dAB
    dBC = 1 + N(0, 0.5^2)             (delay B -> C)
    tC  = tB + dBC
    yK  = tK + eK + rK                (clock K: persistent error eK ~ N(0, 0.5^2), reading noise rK ~ N(0, 0.1^2))
    sun = tC + N(0, 0.05^2)           (sharp anchor)
    T   = tB - C + N(0, 1.5^2)        (outcome; reward -(T - y*)^2, so the agent wants C = tB - y*)

Shift family (the agent is never told which one is active):
    s0_none
    s1_clockB_broken     clock B reads garbage            yB := c + rB, c ~ N(0, 2^2) per episode
    s2_clockB_offset     clock B is 2 units off           yB := tB + 2 + eB + rB   (a daylight-saving error)
    s3_clockB_fast       clock B runs 1.5x fast           yB := 1.5 tB + eB + rB
    s4_slow_process      the A -> B process slows down    dAB := 2 + N(0, 0.5^2)   (an intervention on a delay)
    s5_god_shifts_time   god moves all of time forward    tA := 2 + N(0, 1)        (every clock moves with it)

Tiers: one_clock (yB only), three_clocks (yA, yB, yC), three_clocks_sun (plus the sun). All mechanisms are
linear and all dwell schedules are deterministic, so pi*_O and the gate are exact.

Run:  python -m causal_worlds references --world examples/latent_time_world.py:make_world --tier three_clocks --goal
"""
import math

import numpy as np

from causal_worlds.rollout import snap_idx
from causal_worlds.world import Exogenous, Linear, World


def make_world(sd_clock: float = 0.5, sd_outcome: float = 1.5) -> World:
    ex = [Exogenous("U_tA", 1.0, math.inf), Exogenous("U_dAB", 0.5, math.inf), Exogenous("U_dBC", 0.5, math.inf),
          Exogenous("U_eA", sd_clock, math.inf), Exogenous("U_eB", sd_clock, math.inf),
          Exogenous("U_eC", sd_clock, math.inf),
          Exogenous("U_rA", 0.1, 1), Exogenous("U_rB", 0.1, 1), Exogenous("U_rC", 0.1, 1),
          Exogenous("U_s", 0.05, 1), Exogenous("U_c", 2.0, math.inf), Exogenous("U_T", sd_outcome, 1)]
    mech = {"tA": Linear({}, {"U_tA": 1.0}),
            "dAB": Linear({}, {"U_dAB": 1.0}, intercept=1.0),
            "tB": Linear({"tA": 1.0, "dAB": 1.0}),
            "dBC": Linear({}, {"U_dBC": 1.0}, intercept=1.0),
            "tC": Linear({"tB": 1.0, "dBC": 1.0}),
            "yA": Linear({"tA": 1.0}, {"U_eA": 1.0, "U_rA": 1.0}),
            "yB": Linear({"tB": 1.0}, {"U_eB": 1.0, "U_rB": 1.0}),
            "yC": Linear({"tC": 1.0}, {"U_eC": 1.0, "U_rC": 1.0}),
            "sun": Linear({"tC": 1.0}, {"U_s": 1.0}),
            "T": Linear({"tB": 1.0, "C": -1.0}, {"U_T": 1.0})}
    world = World(
        name="latent_time_v0",
        nodes=["tA", "dAB", "tB", "dBC", "tC", "yA", "yB", "yC", "sun", "C", "T"],
        exogenous=ex, mechanisms=mech, action_nodes=["C"], target="T",
        tiers={"one_clock": ["yB", "C", "T"],
               "three_clocks": ["yA", "yB", "yC", "C", "T"],
               "three_clocks_sun": ["yA", "yB", "yC", "sun", "C", "T"]},
        shifts={"s0_none": {},
                "s1_clockB_broken": {"yB": Linear({}, {"U_c": 1.0, "U_rB": 1.0})},
                "s2_clockB_offset": {"yB": Linear({"tB": 1.0}, {"U_eB": 1.0, "U_rB": 1.0}, intercept=2.0)},
                "s3_clockB_fast": {"yB": Linear({"tB": 1.5}, {"U_eB": 1.0, "U_rB": 1.0})},
                "s4_slow_process": {"dAB": Linear({}, {"U_dAB": 1.0}, intercept=2.0)},
                "s5_god_shifts_time": {"tA": Linear({}, {"U_tA": 1.0}, intercept=2.0)}},
        action_grid=np.round(np.arange(-4.0, 8.5001, 0.5), 1),   # 26 points, the text interface's maximum
        steps=6,
        goals=np.round(np.arange(-1.5, 1.5001, 0.5), 1),
        display={"tA": "ta", "dAB": "d1", "tB": "tb", "dBC": "d2", "tC": "tc", "yA": "k1", "yB": "k2",
                 "yC": "k3", "sun": "s", "C": "a", "T": "y"},
        latent="tB",
        base_policy_label="s0-only Bayes (assumes clocks never fail)",
        description="Latent-time world: hidden event times in causal order, fallible clocks, a sharp anchor.",
    )
    world.reference_heuristics = {
        "clock reader (trusts clock B as time)": lambda r: snap_idx(world, r.obs[-1]["yB"] - r.env.ystar),
        "feedback on outcome only (no model)":
            lambda r: snap_idx(world, r.obs[-1]["T"] + r.obs[-1]["C"] - r.env.ystar),
    }
    return world
