"""
Interactive, resettable simulation of a World.

`EnvBatch` runs n parallel episodes of one shift. All exogenous noise is drawn at reset, in the order the
exogenous terms are declared (common random numbers), so the same seed gives the same world whatever the agent
does, and a GRPO group can replay one world for several sampled action sequences.

`CausalWorldSimulator` is the single-episode interface (reset / step returning masked observations and reward).
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .world import World


def _draw_path(rng: np.random.Generator, e, n: int, T: int) -> np.ndarray:
    """Exogenous path of shape (n,) for persistent terms, else (n, T)."""
    if e.persistent:
        return rng.normal(0.0, e.sd, n)
    if isinstance(e.dwell, tuple):
        vals = rng.normal(0.0, e.sd, (n, T))
        mu, s = e.dwell
        lengths = np.maximum(1, np.round(rng.normal(mu, s, (n, T)))).astype(int) if s > 0 else \
            np.full((n, T), max(1, int(round(mu))))
        path = np.empty((n, T))
        for i in range(n):
            t, j = 0, 0
            while t < T:
                path[i, t:t + lengths[i, j]] = vals[i, j]
                t += lengths[i, j]
                j += 1
        return path
    k = int(e.dwell)
    if k == 1:
        return rng.normal(0.0, e.sd, (n, T))
    blocks = rng.normal(0.0, e.sd, (n, math.ceil(T / k)))
    return np.repeat(blocks, k, axis=1)[:, :T]


class EnvBatch:
    """n parallel episodes of one shift; observations are dicts node -> (n,) arrays (every node, unmasked)."""

    def __init__(self, world: World, shift: str, n: int, seed, goal: bool = False, repeat: int = 1,
                 do: Optional[Mapping[str, np.ndarray]] = None):
        """seed: an int (n episodes from one stream), or a list of ints (one episode per seed, each drawn exactly as
        EnvBatch(world, shift, 1, s) would draw it, so a seed means the same world wherever it appears).
        do: experimenter interventions {node: value or (n,) values} applied at every step."""
        if shift not in world.shifts:
            raise KeyError(f"unknown shift {shift!r}; choose from {list(world.shifts)}")
        self.world, self.shift = world, shift
        T = world.steps + 1
        if goal and world.goals is None:
            raise ValueError("goal mode needs world.goals")
        if np.ndim(seed) == 0:
            rng = np.random.default_rng(seed)
            self.n = n
            self.U: Dict[str, np.ndarray] = {e.name: _draw_path(rng, e, n, T) for e in world.exogenous}
            # drawn last: fixed-goal streams are unchanged
            self.ystar = rng.choice(world.goals, n) if goal else np.full(n, float(world.setpoint))
        else:
            rows = [EnvBatch(world, shift, 1, int(s), goal) for s in seed]
            self.n = len(rows)
            self.U = {e.name: np.concatenate([r.U[e.name] for r in rows]) for e in world.exogenous}
            self.ystar = np.concatenate([r.ystar for r in rows])
        self.do = {k: np.asarray(v, dtype=float) for k, v in (do or {}).items()}
        if repeat > 1:   # GRPO groups: identical world and noise, different sampled actions
            self.U = {k: np.repeat(v, repeat, axis=0) for k, v in self.U.items()}
            self.ystar = np.repeat(self.ystar, repeat, axis=0)
            self.do = {k: (np.repeat(v, repeat, axis=0) if v.ndim else v) for k, v in self.do.items()}
            self.n = self.n * repeat
        self.t = 0

    def u_at(self, t: int, white: bool = True) -> Dict[str, np.ndarray]:
        """Exogenous values at step t. With white=False, every-step (white) terms are set to zero."""
        out = {}
        for e in self.world.exogenous:
            v = self.U[e.name]
            v = v if v.ndim == 1 else v[:, t]
            out[e.name] = v if (white or not e.white) else np.zeros_like(v)
        return out

    def _values(self, t: int, a: np.ndarray, white: bool = True) -> Dict[str, np.ndarray]:
        acts = {name: np.asarray(a if a.ndim == 1 else a[:, j]) for j, name in enumerate(self.world.action_nodes)} \
            if len(self.world.action_nodes) > 1 else {self.world.action_nodes[0]: a}
        return self.world.forward(self.shift, self.u_at(t, white), acts, self.do)

    def reset(self) -> Dict[str, np.ndarray]:
        self.t = 0
        a0 = np.full(self.n, float(self.world.passive_action)) if len(self.world.action_nodes) == 1 else \
            np.full((self.n, len(self.world.action_nodes)), float(self.world.passive_action))
        return self._values(0, a0)

    def step(self, a: np.ndarray) -> Dict[str, np.ndarray]:
        if self.t >= self.world.steps:
            raise RuntimeError(f"episode is over after {self.world.steps} decisions")
        self.t += 1
        return self._values(self.t, np.asarray(a, dtype=float).copy())

    def peek_target(self, a: np.ndarray, t: Optional[int] = None, white: bool = True) -> np.ndarray:
        """Target value that step(a) would produce at step t (default: the next step), without advancing.
        `a` may be (n,) or (n, K) for K candidate actions per episode (single-actuator worlds)."""
        t = self.t + 1 if t is None else t
        a = np.asarray(a, dtype=float)
        if a.ndim == 2 and len(self.world.action_nodes) == 1:
            u = {k: (v[:, None] if v.ndim == 1 else v) for k, v in self.u_at(t, white).items()}
            do = {k: (v[:, None] if v.ndim == 1 else v) for k, v in self.do.items()}
            vals = self.world.forward(self.shift, u, {self.world.action_nodes[0]: a}, do)
            return np.broadcast_to(vals[self.world.target], a.shape)
        return self._values(t, a, white)[self.world.target]

    def white_target_sd(self) -> float:
        """Standard deviation of the white-noise part of the target (linear worlds): one verifier draw."""
        rf = self.world.reduced_form(self.shift)
        a = rf.alpha[self.world.target]
        return float(math.sqrt(sum(a[i] ** 2 * e.sd ** 2 for i, e in enumerate(self.world.exogenous) if e.white)))


class CausalWorldSimulator:
    """Single-episode interface: reset() -> masked observation; step({actuator: value}) -> (obs, reward, info)."""

    def __init__(self, world: World, tier: Optional[str] = None, seed: int = 42):
        self.world = world
        self.tier = tier or next(iter(world.tiers))
        self.rng = np.random.default_rng(seed)
        self.env: Optional[EnvBatch] = None

    def _mask(self, vals: Mapping[str, np.ndarray]) -> Dict[str, float]:
        return {k: round(float(vals[k][0]), 4) for k in self.world.tiers[self.tier]}

    def reset(self, shift: Optional[str] = None, seed: Optional[int] = None, goal: bool = False) -> Dict[str, float]:
        shift = shift or self.world.base_shift
        seed = int(self.rng.integers(1 << 30)) if seed is None else seed
        self.env = EnvBatch(self.world, shift, 1, seed, goal)
        self._last = self.env.reset()
        return self._mask(self._last)

    @property
    def setpoint(self) -> float:
        return float(self.env.ystar[0])

    def step(self, action: Mapping[str, float]) -> Tuple[Dict[str, float], float, Dict]:
        if set(action) != set(self.world.action_nodes):
            raise PermissionError(f"the agent may only set {self.world.action_nodes}, got {list(action)}")
        a = np.array([[action[k] for k in self.world.action_nodes]]) if len(self.world.action_nodes) > 1 else \
            np.array([float(action[self.world.action_nodes[0]])])
        vals = self.env.step(a)
        y = float(vals[self.world.target][0])
        reward = -(y - self.setpoint) ** 2
        info = {"t": self.env.t, "shift": self.env.shift, "full_state": {k: float(v[0]) for k, v in vals.items()},
                "exogenous": {k: float(v[0]) for k, v in self.env.u_at(self.env.t).items()}}
        return self._mask(vals), reward, info

    def sample_passive(self, n: int, shift: Optional[str] = None, seed: int = 0) -> List[Dict[str, float]]:
        """Observational data at t = 0 (no agent action), one row per independent episode."""
        env = EnvBatch(self.world, shift or self.world.base_shift, n, seed)
        vals = env.reset()
        return [{k: float(vals[k][i]) for k in self.world.tiers[self.tier]} for i in range(n)]
