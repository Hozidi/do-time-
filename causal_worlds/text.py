"""
Text interface: anonymised symbolic prompts, SFT data, the law-agnostic warm-up and the shared prompt bank.

Variables are shown under neutral names (world.display) so lexical priors do not leak the mechanism, and each
grid action is a single letter token (A, B, ...), which gives exact action logits and a clean decision position
for reading hidden states.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .rollout import Rollout, snap_idx
from .world import World


def symbols(world: World) -> List[str]:
    return [chr(ord("A") + i) for i in range(len(world.action_grid))]


def _codes(world: World) -> str:
    return " ".join(f"{s}={v:+.1f}" for s, v in zip(symbols(world), world.action_grid))


def header(world: World, goal_value: Optional[float] = None) -> str:
    d = world.display
    act, tgt = d[world.action_nodes[0]], d[world.target]
    aim = f"{world.setpoint:g}" if goal_value is None else f"{goal_value:+.1f}"
    return (f"Control task. At each step choose one action code; it sets {act}. The aim is to keep {tgt} as close to "
            f"{aim} as possible.\nAction codes: " + _codes(world) + "\n")


def _line(world: World, obs_t: Dict[str, float], t: int, keys: List[str]) -> str:
    return f"t={t} " + " ".join(f"{world.display[k]}={obs_t[k]:+.2f}" for k in keys) + " | next action:"


def render(world: World, obs: List[Dict[str, float]], actions: List[int], tier: str, close_last: bool = False,
           goal_value: Optional[float] = None):
    """Prompt for the decision after the last observation. If close_last, the last line carries actions[-1] too
    (training text). Returns (text, character positions of each action-symbol letter)."""
    keys = world.tiers[tier]
    syms = symbols(world)
    text, pos = header(world, goal_value), []
    n_lines = len(obs)
    for t in range(n_lines):
        text += _line(world, obs[t], t, keys)
        if t < len(actions):
            text += " "
            pos.append(len(text))
            text += syms[actions[t]]
            if t < n_lines - 1:
                text += "\n"
        else:
            assert t == n_lines - 1, "only the last line may be open"
    if not close_last:
        assert len(actions) == n_lines - 1
    return text, pos


def episode_obs(r: Rollout, i: int, upto: int) -> List[Dict[str, float]]:
    return [{k: float(o[k][i]) for k in r.world.nodes} for o in r.obs[: upto + 1]]


def goal_of(r: Rollout, i: int) -> Optional[float]:
    return float(r.env.ystar[i]) if r.goal else None


def make_sft_data(world: World, tier: str, train_shifts: List[str], teacher: str, episodes_per_shift: int,
                  seed: int, eps: float = 0.2, goal: bool = False) -> List[Dict]:
    """Behaviour = teacher with prob 1-eps, uniform random action with prob eps (masked from the loss), so the
    model sees off-teacher histories but is only ever supervised on teacher actions.
    teacher: "piO" (Bayes-optimal over Sigma) or "s0" (Bayes-optimal for a world without shifts)."""
    rng = np.random.default_rng(seed)
    out = []
    G = len(world.action_grid)
    for j, s in enumerate(train_shifts):
        r = Rollout(world, tier, s, episodes_per_shift, seed + 104729 * (j + 1), goal)
        labels, mask = [], []
        for k in range(world.steps):
            a_t = r.a_star() if teacher == "piO" else r.a_s0()
            rand = rng.random(r.n) < eps
            a = np.where(rand, rng.integers(0, G, r.n), a_t)
            labels.append(a_t)
            mask.append(~rand)
            r.step(a)
        for i in range(r.n):
            acts = [int(r.actions[k][i]) for k in range(world.steps)]
            text, pos = render(world, episode_obs(r, i, world.steps - 1), acts, tier, close_last=True,
                               goal_value=goal_of(r, i))
            out.append({"text": text, "sym_pos": pos, "actions": acts,
                        "labels": [int(labels[k][i]) for k in range(world.steps)],
                        "loss_mask": [bool(mask[k][i]) for k in range(world.steps)], "shift": s})
    rng.shuffle(out)
    return out


def make_warmup_data(world: World, n: int, seed: int, goal: bool) -> List[Dict]:
    """Law-agnostic format warm-up: 'Requested value: v | next action:' -> code nearest v. Teaches what the action
    codes mean and what goes in the action slot, and nothing about the world's mechanisms or shifts."""
    rng = np.random.default_rng(seed + 777)
    g = world.action_grid
    lo, hi = g[0] - (g[1] - g[0]) / 2, g[-1] + (g[-1] - g[-2]) / 2
    syms = symbols(world)
    out = []
    for _ in range(n):
        v = float(rng.uniform(lo, hi))
        head = header(world, float(rng.choice(world.goals))) if goal else header(world)
        text = head + f"Requested value: {v:+.2f} | next action:" + " "
        lab = int(snap_idx(world, np.array([v]))[0])
        out.append({"text": text + syms[lab], "sym_pos": [len(text)], "actions": [lab], "labels": [lab],
                    "loss_mask": [True], "shift": "warmup"})
    return out


def make_prompt_bank(world: World, goal: bool, n_per_shift: int, seed: int = 424242, behaviour_tier: str = "partial"):
    """Fixed decisions shared by every arm: pi*_O behaviour in `behaviour_tier`, rendered for every tier so agents
    with different observability see the same world states. Rows are paired across arms and runs."""
    prompts = {t: [] for t in world.tiers}
    lat = world.latent
    meta = {k: [] for k in (lat, "mu_O", "goal", "shift", "episode", "t", "a_star")}
    for j, s in enumerate(world.shifts):
        r = Rollout(world, behaviour_tier, s, n_per_shift, seed + 31 * j, goal)
        for k in range(world.steps):
            a = r.a_star()
            for i in range(r.n):
                acts = [int(x[i]) for x in r.actions]
                for tier in world.tiers:
                    prompts[tier].append(render(world, episode_obs(r, i, r.k), acts, tier, goal_value=goal_of(r, i))[0])
            for key, val in ((lat, r.obs[-1][lat]), ("mu_O", r.f_O.posterior_mean(lat)), ("goal", r.env.ystar),
                             ("shift", np.full(r.n, j)), ("episode", np.arange(r.n) + 10000 * j),
                             ("t", np.full(r.n, k)), ("a_star", a)):
                meta[key].append(np.asarray(val).copy())
            r.step(a)
    return prompts, {k: np.concatenate(v) for k, v in meta.items()}
