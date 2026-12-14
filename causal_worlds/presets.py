"""
Ready-made worlds.

lcw_pilot_v2    The world behind the proposal's pilot (Section 4). Reproduces reference/pilot.py exactly:
                same structural equations, shift family, noise streams, prompts and action grid.
hvac_notebook   The first Colab version (Learning_Causal_Worlds_Full_Pipeline): weather W redrawn after a random
                dwell of about 5 steps, hard interventions do(F = c) as shifts. Simulation only, since random
                dwell times have no exact filter.
hvac_periodic   The same world with a fixed 5-step dwell, which keeps the exact filter.

Use get_world(name) or `--world name` on the command line; a custom world can be passed as "path/to/file.py:fn".
"""
from __future__ import annotations

import importlib.util
import math

import numpy as np

from .rollout import snap_idx
from .world import Constant, Exogenous, Linear, World


def lcw_pilot_v2() -> World:
    """W -> F, W -> T, C -> T. W hidden and persistent per episode; F a clean proxy; T noisy feedback.

      W ~ N(mu_sigma, 0.8^2) per episode     F = 1.5 W + N(0, 0.2^2)     T = 2 W - C + N(0, 1.0^2)
      shifts: s0_none, s1_proxy_decoupled (F := c + u, c ~ N(0, 1.5^2) per episode),
              s2_proxy_flipped (F := -1.5 W + u), s3_W_mean_shift (W ~ N(1, 0.8^2))
    """
    F_GAIN = 1.5
    world = World(
        name="lcw_pilot_v2",
        nodes=["W", "F", "C", "T"],
        exogenous=[Exogenous("U_W", 0.8, math.inf), Exogenous("U_c", 1.5, math.inf),
                   Exogenous("U_F", 0.2, 1), Exogenous("U_T", 1.0, 1)],
        mechanisms={"W": Linear({}, {"U_W": 1.0}),
                    "F": Linear({"W": F_GAIN}, {"U_F": 1.0}),
                    "T": Linear({"W": 2.0, "C": -1.0}, {"U_T": 1.0})},
        action_nodes=["C"],
        target="T",
        tiers={"full": ["W", "F", "C", "T"], "partial": ["F", "C", "T"], "minimal": ["C", "T"]},
        shifts={"s0_none": {},
                "s1_proxy_decoupled": {"F": Linear({}, {"U_c": 1.0, "U_F": 1.0})},
                "s2_proxy_flipped": {"F": Linear({"W": -F_GAIN}, {"U_F": 1.0})},
                "s3_W_mean_shift": {"W": Linear({}, {"U_W": 1.0}, intercept=1.0)}},
        action_grid=np.round(np.arange(-6.0, 6.0001, 0.5), 1),
        steps=6,
        goals=np.round(np.arange(-1.5, 1.5001, 0.5), 1),
        display={"W": "h", "F": "p", "C": "a", "T": "y"},
        latent="W",
        base_policy_label="s0-only Bayes (best uncertified)",
        description="Pilot world v2 of Learning Causal Worlds (hidden confounder, proxy sensor, noisy feedback).",
    )
    world.reference_heuristics = {
        "feedback on T only (no model)": lambda r: snap_idx(world, r.obs[-1]["T"] + r.obs[-1]["C"] - r.env.ystar),
        "F shortcut (2F/1.5)": lambda r: snap_idx(world, 2 * r.obs[-1]["F"] / F_GAIN - r.env.ystar),
    }
    return world


def _hvac(dwell) -> World:
    return World(
        name="hvac_notebook" if isinstance(dwell, tuple) else "hvac_periodic",
        nodes=["W", "F", "C", "T"],
        exogenous=[Exogenous("U_W", 2.0, dwell), Exogenous("U_F", 0.1, 1), Exogenous("U_T", 0.1, 1)],
        mechanisms={"W": Linear({}, {"U_W": 1.0}),
                    "F": Linear({"W": 1.5}, {"U_F": 1.0}),
                    "T": Linear({"W": 2.0, "C": -1.0}, {"U_T": 1.0})},
        action_nodes=["C"],
        target="T",
        tiers={"full": ["W", "F", "C", "T"], "partial": ["F", "C", "T"], "minimal": ["C", "T"]},
        shifts={"sigma_0": {}, "sigma_1_F_high": {"F": Constant(4.0)}, "sigma_2_F_low": {"F": Constant(-4.0)},
                "sigma_3_F_off": {"F": Constant(0.0)}},
        action_grid=np.round(np.arange(-5.0, 5.0001, 0.5), 1),
        steps=6,
        display={"W": "h", "F": "p", "C": "a", "T": "y"},
        latent="W",
        description="Micro-HVAC world from the first notebook (weather, fan sensor, cooling valve, temperature).",
    )


def hvac_notebook() -> World:
    return _hvac((5.0, 1.0))


def hvac_periodic() -> World:
    return _hvac(5)


PRESETS = {"lcw_pilot_v2": lcw_pilot_v2, "hvac_notebook": hvac_notebook, "hvac_periodic": hvac_periodic}


def patient_time_v0() -> World:
    """Fake patient with a hidden timeline and a fallible hospital record (see patient_time_world.py)."""
    from .patient_time_world import make_world
    return make_world()


PRESETS["patient_time_v0"] = patient_time_v0


def get_world(spec: str = "lcw_pilot_v2") -> World:
    """A preset name, or 'path/to/file.py:function' returning a World."""
    if spec in PRESETS:
        return PRESETS[spec]()
    if ":" in spec:
        path, fn = spec.rsplit(":", 1)
        mod_spec = importlib.util.spec_from_file_location("custom_world", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return getattr(mod, fn)()
    raise KeyError(f"unknown world {spec!r}; presets: {list(PRESETS)}, or pass 'file.py:function'")
