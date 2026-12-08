"""
SCMStudio: build a World step by step (arrows, roles, tiers, mechanisms, noise schedules, shifts), draw it, and
compile it. Also a random-world generator with controlled size and parent fan-in that produces pilot-style tasks
(a persistent hidden cause, proxies that a shift can break or flip, an actuator and a target).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from .world import Constant, Custom, Exogenous, Linear, Mechanism, Polynomial, World


class SCMStudio:
    """Fluent builder. Every non-action node gets its own exogenous term U_<node> (sd 1, redrawn every step)
    unless you change it with set_exogenous; mechanisms default to random linear once a node has parents."""

    def __init__(self, nodes: Sequence[str], seed: int = 42, name: str = "studio_world"):
        self.nodes = list(nodes)
        self.edges: List[Tuple[str, str]] = []
        self.rng = np.random.default_rng(seed)
        self.name = name
        self.action_nodes: List[str] = []
        self.target: Optional[str] = None
        self.tiers: Dict[str, List[str]] = {}
        self.exo: Dict[str, Exogenous] = {}
        self.mech: Dict[str, Mechanism] = {}
        self.shifts: Dict[str, Dict[str, Mechanism]] = {"none": {}}
        self.extra_exo: List[Exogenous] = []
        self.kw: Dict = {}

    # ---- structure ---------------------------------------------------------------------------
    def add_arrows(self, edge_list: Sequence[Tuple[str, str]]) -> "SCMStudio":
        g = nx.DiGraph(self.edges + list(edge_list))
        g.add_nodes_from(self.nodes)
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError(f"cannot add arrows, cycle detected: {list(nx.simple_cycles(g))}")
        self.edges += [e for e in edge_list if e not in self.edges]
        return self

    def parents(self, node: str) -> List[str]:
        return [u for u, v in self.edges if v == node]

    def set_roles(self, actions: Sequence[str], target: str, setpoint: float = 0.0) -> "SCMStudio":
        self.action_nodes, self.target = list(actions), target
        self.kw["setpoint"] = setpoint
        return self

    def add_tier(self, name: str, observed: Sequence[str]) -> "SCMStudio":
        self.tiers[name] = list(observed)
        return self

    def set_exogenous(self, node: str, sd: float = 1.0, dwell=1) -> "SCMStudio":
        """Noise scale and dwell schedule of U_<node>: 1 = every step, k = every k steps, math.inf = once per
        episode, (mean, sd) = random dwell (simulation only)."""
        self.exo[node] = Exogenous(f"U_{node}", sd, dwell)
        return self

    # ---- mechanisms --------------------------------------------------------------------------
    def set_mechanism(self, node: str, mode: str = "random_linear", weights: Optional[Dict[str, float]] = None,
                      expr: Optional[str] = None, degree: int = 2, intercept: float = 0.0) -> "SCMStudio":
        """mode: 'root' (V = U), 'linear' (given weights), 'random_linear', 'random_poly', or 'custom' (formula
        over parent names, `u` for the node's own noise, numpy as np)."""
        pa, u = self.parents(node), f"U_{node}"
        if mode == "root" or (not pa and mode != "custom"):
            self.mech[node] = Linear({}, {u: 1.0}, intercept)
        elif mode == "linear":
            self.mech[node] = Linear({p: float(weights[p]) for p in pa}, {u: 1.0}, intercept)
        elif mode == "random_linear":
            self.mech[node] = Linear({p: round(float(self.rng.uniform(0.5, 2.0) * self.rng.choice([-1, 1])), 2)
                                      for p in pa}, {u: 1.0}, intercept)
        elif mode == "random_poly":
            lin = {p: round(float(self.rng.uniform(0.5, 1.5) * self.rng.choice([-1, 1])), 2) for p in pa}
            poly = {p: round(float(self.rng.uniform(0.2, 0.8) * self.rng.choice([-1, 1])), 2) for p in pa}
            self.mech[node] = Polynomial(lin, poly, degree, {u: 1.0}, intercept)
        elif mode == "custom":
            self.mech[node] = Custom(expr, pa, [u])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return self

    def add_shift(self, name: str, changes: Dict[str, Mechanism]) -> "SCMStudio":
        """A shift replaces the mechanisms of some nodes, e.g. {"F": Constant(4.0)} for do(F = 4)."""
        self.shifts[name] = dict(changes)
        return self

    def configure(self, **kw) -> "SCMStudio":
        """Other World fields: action_grid, steps, goals, display, latent, passive_action."""
        self.kw.update(kw)
        return self

    # ---- compile -----------------------------------------------------------------------------
    def add_exogenous(self, name: str, sd: float = 1.0, dwell=1) -> "SCMStudio":
        """An extra exogenous term that a shifted mechanism can use (e.g. a fresh per-episode offset)."""
        self.extra_exo.append(Exogenous(name, sd, dwell))
        return self

    def build(self) -> World:
        if self.target is None or not self.action_nodes:
            raise ValueError("call set_roles(actions=[...], target=...) first")
        for v in self.nodes:
            if v in self.action_nodes:
                continue
            if v not in self.exo:
                self.exo[v] = Exogenous(f"U_{v}", 1.0, 1)
            if v not in self.mech:
                self.set_mechanism(v, "random_linear" if self.parents(v) else "root")
        tiers = self.tiers or {"full": list(self.nodes)}
        return World(nodes=self.nodes, mechanisms=dict(self.mech), exogenous=list(self.exo.values()) + self.extra_exo,
                     action_nodes=self.action_nodes, target=self.target, tiers=tiers, shifts=self.shifts,
                     name=self.name, **self.kw)

    def draw(self, tier: Optional[str] = None, ax=None, title: Optional[str] = None):
        return draw_world(self.build(), tier=tier, ax=ax, title=title)


def draw_world(world: World, tier: Optional[str] = None, shift: Optional[str] = None, ax=None,
               title: Optional[str] = None):
    """Draw the DAG left to right by topological generation; roles by line style (hidden dashed, actuator bold,
    target double). Plain white figure."""
    import matplotlib.pyplot as plt
    tier = tier or next(iter(world.tiers))
    g = world._graphs[shift or world.base_shift]
    layers = list(nx.topological_generations(g))
    pos = {}
    for li, layer in enumerate(layers):
        for ni, v in enumerate(sorted(layer, key=world.nodes.index)):
            pos[v] = (li * 3.0, -(ni - (len(layer) - 1) / 2) * 1.8)
    if ax is None:
        _, ax = plt.subplots(figsize=(2.6 * len(layers) + 2, 1.6 * max(len(l) for l in layers) + 1.5))
    R = 0.55
    for u, v in g.edges():
        (x0, y0), (x1, y1) = pos[u], pos[v]
        d = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        ax.annotate("", xy=(x1 - ux * (R + 0.04), y1 - uy * (R + 0.04)), xytext=(x0 + ux * R, y0 + uy * R),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.3", color="black", lw=1.2,
                                    shrinkA=0, shrinkB=0), zorder=6)
    obs = set(world.tiers[tier])
    for v, (x, y) in pos.items():
        role = "actuator" if v in world.action_nodes else "target" if v == world.target else \
            "observed" if v in obs else "hidden"
        ls = "--" if role == "hidden" else "-"
        lw = 2.4 if role in ("actuator", "target") else 1.2
        ax.add_patch(plt.Circle((x, y), 0.55, facecolor="white", edgecolor="black", ls=ls, lw=lw, zorder=3))
        if role == "target":
            ax.add_patch(plt.Circle((x, y), 0.45, facecolor="white", edgecolor="black", lw=1.0, zorder=4))
        ax.text(x, y, v, ha="center", va="center", fontsize=12, zorder=5)
        ax.text(x, y - 0.85, role, ha="center", va="top", fontsize=8, color="0.3")
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.6, max(ys) + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"{world.name}: tier '{tier}' (dashed = hidden)", fontsize=11)
    return ax


def random_world(num_nodes: int = 6, max_fan_in: int = 2, edge_prob: float = 0.5, n_hidden: int = 1,
                 mechanism: str = "linear", steps: int = 6, seed: int = 0) -> World:
    """Random pilot-style task.

    Nodes V0..V{n-1}. The first n_hidden nodes are persistent hidden causes (U drawn once per episode).
    V{n_hidden} is the actuator (no parents). The last node is the target; it always has the actuator and at least
    one hidden cause as parents. Middle nodes are observed sensors with at most max_fan_in parents among earlier
    nodes. Shift family: for every sensor with a hidden parent, 'decoupled' (its parents replaced by a fresh
    episode-level term) and 'flipped' (its weights negated); plus a mean shift on each hidden root.
    mechanism: 'linear' (exact filter available) or 'poly' (degree-2 terms; simulation only).
    """
    rng = np.random.default_rng(seed)
    if num_nodes < n_hidden + 3:
        raise ValueError("need at least n_hidden + 3 nodes (hidden causes, actuator, one sensor, target)")
    V = [f"V{i}" for i in range(num_nodes)]
    hidden, act, target = V[:n_hidden], V[n_hidden], V[-1]
    sensors = V[n_hidden + 1:-1]
    parents: Dict[str, List[str]] = {v: [] for v in V}
    for j, v in enumerate(V):
        if v in hidden or v == act:
            continue
        cands = [p for p in V[:j] if p != act]
        rng.shuffle(cands)
        chosen = [p for p in cands if rng.random() < edge_prob][:max_fan_in]
        if v in sensors and not any(p in hidden for p in chosen):
            chosen = ([rng.choice(hidden)] + chosen)[:max_fan_in]
        if v == target:
            if not any(p in hidden for p in chosen):
                chosen = [rng.choice(hidden)] + chosen
            chosen = list(dict.fromkeys(chosen[:max(1, max_fan_in - 1)] + [act]))
        parents[v] = chosen

    def w():
        return round(float(rng.uniform(0.5, 1.5) * rng.choice([-1, 1])), 2)

    exo = [Exogenous(f"U_{h}", 1.0, math.inf) for h in hidden]
    exo += [Exogenous(f"U_{v}", round(float(rng.uniform(0.1, 0.5)), 2), 1) for v in V if v not in hidden and v != act]
    mech: Dict[str, Mechanism] = {}
    for v in V:
        if v == act:
            continue
        pa = parents[v]
        lin = {p: (-1.0 if p == act else w()) for p in pa}
        if mechanism == "poly" and pa and v != target:
            mech[v] = Polynomial(lin, {p: round(float(rng.uniform(0.1, 0.4)), 2) for p in pa}, 2, {f"U_{v}": 1.0})
        else:
            mech[v] = Linear(lin, {f"U_{v}": 1.0})
    shifts: Dict[str, Dict[str, Mechanism]] = {"none": {}}
    for s in sensors:
        if any(p in hidden for p in parents[s]) and isinstance(mech[s], Linear):
            exo.append(Exogenous(f"C_{s}", 1.5, math.inf))
            shifts[f"{s}_decoupled"] = {s: Linear({}, {f"C_{s}": 1.0, f"U_{s}": 1.0})}
            shifts[f"{s}_flipped"] = {s: Linear({p: -c for p, c in mech[s].weights.items()}, {f"U_{s}": 1.0})}
    for h in hidden:
        shifts[f"{h}_mean_shift"] = {h: Linear({}, {f"U_{h}": 1.0}, intercept=1.0)}
    mech.update({h: Linear({}, {f"U_{h}": 1.0}) for h in hidden})
    tiers = {"full": list(V), "partial": [v for v in V if v not in hidden], "minimal": [act, target]}
    return World(nodes=V, mechanisms=mech, exogenous=exo, action_nodes=[act], target=target, tiers=tiers,
                 shifts=shifts, steps=steps, goals=np.round(np.arange(-1.5, 1.5001, 0.5), 1), latent=hidden[0],
                 name=f"random_{num_nodes}n_fanin{max_fan_in}_{mechanism}_seed{seed}",
                 display={v: f"x{i}" for i, v in enumerate(V)})
