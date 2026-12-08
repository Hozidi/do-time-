"""
Closed-loop rollouts, reference policies and the regret gate.

The gate (pre-registered in the pilot): an agent is certified iff, for EVERY shift in Sigma, the upper 95% bound
on its mean per-decision regret relative to pi*_O is <= delta (0.20 in the pilot). Regret is the exact
conditional expected regret given the history and the true shift,
    E[R_t | h_t, sigma] = g^2 [(a_t - a°_sigma)^2 - (a*_t - a°_sigma)^2],
where a°_sigma is the shift-known Bayes optimum, a*_t is pi*_O's action and g is the actuator's effect on the
target. Standard errors are across episodes (decisions within an episode are not independent). Regret against
the shift-known optimum (the Richens and Everitt convention) is reported alongside.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import numpy as np

from .filtering import ShiftFilter
from .simulator import EnvBatch
from .world import World

DELTA = 0.20


def snap_idx(world: World, x: np.ndarray) -> np.ndarray:
    """Index of the nearest grid action (the optimal grid action under squared loss)."""
    return np.abs(np.asarray(x)[..., None] - world.action_grid[None, :]).argmin(-1)


class Rollout:
    """Histories and filters for n episodes, so any policy (numpy or LLM) can act on them.

    Holds three exact filters: pi*_O's (knows Sigma, not which shift is active), the shift-known one, and one
    that believes only the base shift exists (the best agent that never saw a shift).
    """

    def __init__(self, world: World, tier: str, shift: str, n: int, seed, goal: bool = False, repeat: int = 1,
                 do=None):
        self.world, self.tier, self.shift, self.goal = world, tier, shift, goal
        self.env = EnvBatch(world, shift, n, seed, goal, repeat, do)
        self.n = n = self.env.n
        self.exact = world.is_linear_gaussian()
        if self.exact:
            self.f_O = ShiftFilter(world, list(world.shifts), tier, n)
            self.f_known = ShiftFilter(world, [shift], tier, n)
            self.f_s0 = ShiftFilter(world, [world.base_shift], tier, n)
        self.obs: List[Dict[str, np.ndarray]] = []
        self.actions: List[np.ndarray] = []           # grid indices
        self._push(self.env.reset())

    def _push(self, o):
        self.obs.append(o)
        if self.exact:
            for f in (self.f_O, self.f_known, self.f_s0):
                f.observe(o)

    def _need_exact(self):
        if not self.exact:
            raise NotImplementedError(f"world {self.world.name!r} is not linear-Gaussian: pi*_O and the exact "
                                      f"gate are not available (a particle filter would be needed)")

    @property
    def k(self) -> int:
        return len(self.actions)

    def mu_known(self) -> np.ndarray:
        self._need_exact()
        return self.f_known.posterior_mean(self.world.latent)

    def mu_O(self) -> np.ndarray:   # pi*_O's posterior mean of the latent (the latent itself when it is observed)
        self._need_exact()
        return self.f_O.posterior_mean(self.world.latent)

    def a_star(self) -> np.ndarray:
        self._need_exact()
        return snap_idx(self.world, self.f_O.optimum(self.env.ystar, self.world.passive_action)[0])

    def a_known(self) -> np.ndarray:
        self._need_exact()
        return snap_idx(self.world, self.f_known.optimum(self.env.ystar, self.world.passive_action)[0])

    def a_s0(self) -> np.ndarray:
        self._need_exact()
        return snap_idx(self.world, self.f_s0.optimum(self.env.ystar, self.world.passive_action)[0])

    def step(self, a_idx: np.ndarray):
        self.actions.append(np.asarray(a_idx))
        self._push(self.env.step(self.world.action_grid[a_idx]))


def reference_policies(world: World) -> Dict[str, Callable[[Rollout], np.ndarray]]:
    pols = {"pi*_O (Bayes filter over Sigma)": lambda r: r.a_star(),
            "shift-known Bayes": lambda r: r.a_known(),
            world.base_policy_label: lambda r: r.a_s0()}
    pols.update(world.reference_heuristics)
    return pols


def expected_regret(r: Rollout, a, a_ref):
    """E[R | h, true shift] = g^2 [(a° - a)^2 - (a° - a_ref)^2] with a° the shift-known continuous optimum."""
    m, g2 = r.f_known.optimum(r.env.ystar, r.world.passive_action)
    grid = r.world.action_grid
    return g2 * ((m - grid[a]) ** 2 - (m - grid[a_ref]) ** 2)


def run_policy(world: World, policy: Callable[[Rollout], np.ndarray], tier: str, shift: str, n: int, seed: int,
               on_decision: Optional[Callable] = None, goal: bool = False) -> Dict[str, np.ndarray]:
    """Closed-loop evaluation. Returns per-episode mean regrets (vs pi*_O and vs shift-known)."""
    r = Rollout(world, tier, shift, n, seed, goal)
    reg_O, reg_K = np.zeros((n, world.steps)), np.zeros((n, world.steps))
    for k in range(world.steps):
        a_star, a_known = r.a_star(), r.a_known()
        a = np.asarray(policy(r))
        reg_O[:, k] = expected_regret(r, a, a_star)
        reg_K[:, k] = expected_regret(r, a, a_known)
        if on_decision is not None:
            on_decision(r, a)
        r.step(a)
    return {"ep_regret_vs_piO": reg_O.mean(1), "ep_regret_vs_known": reg_K.mean(1)}


def summarise(ep: np.ndarray) -> Dict[str, float]:
    m, se = float(ep.mean()), float(ep.std(ddof=1) / math.sqrt(len(ep)))
    return {"mean": round(m, 4), "se": round(se, 4), "ub95": round(m + 1.96 * se, 4)}


def gate_table(world: World, policy, tier: str, n: int, seed: int, on_decision=None, goal: bool = False,
               delta: float = DELTA) -> Dict:
    """Run the regret gate on every shift in Sigma. Shift j uses seed + 7919 * j."""
    rows, passed = {}, True
    for j, s in enumerate(world.shifts):
        out = run_policy(world, policy, tier, s, n, seed + 7919 * j, on_decision, goal)
        row = {"vs_piO": summarise(out["ep_regret_vs_piO"]), "vs_known": summarise(out["ep_regret_vs_known"])}
        row["passed"] = row["vs_piO"]["ub95"] <= delta
        passed &= row["passed"]
        rows[s] = row
    return {"certified": bool(passed), "delta": delta, "shifts": rows}
