"""
World specification: an acyclic structural causal model (SCM) with roles, observability tiers and a shift family.

An SCM here is a DAG G = (V, E) with structural equations V_i = f_i(Pa(V_i), U_i). The exogenous terms U are
declared once for the whole world, each with a Gaussian scale and a dwell schedule (how often it is redrawn).
A shift (an element of the shift family Sigma) replaces some mechanisms f_i and leaves U untouched, which is
exactly what an intervention on an SCM is: hard interventions do(V_i = c), soft interventions that change f_i,
and shifts on a root's distribution (by changing its intercept) are all expressed this way.

Roles follow A <= O <= V with target Y in O \\ A:
  V  every node
  O  the nodes an agent observes (one set per observability tier, e.g. "full" and "partial")
  A  actuator nodes, set by the agent at every decision (a hard intervention do(A = a))
  Y  the control target; reward is -(Y - y*)^2

When every mechanism is linear and every dwell schedule is deterministic, each node is an affine function of the
exogenous state, the actions and the intercepts. `World.reduced_form` returns that map, and it is what makes the
Bayes filter in `filtering.py` (and hence the observability-specific optimal policy pi*_O) exact.
"""
from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

Dwell = Union[int, float, Tuple[float, float]]


# ============================================================================================
# Exogenous terms
# ============================================================================================
@dataclass(frozen=True)
class Exogenous:
    """A Gaussian exogenous term U ~ N(0, sd^2) with a dwell schedule.

    dwell = 1          redrawn at every step (sensor or actuator noise)
    dwell = k (int)    redrawn every k steps (a slow context with a fixed period)
    dwell = math.inf   drawn once per episode (a persistent hidden cause)
    dwell = (mu, s)    redrawn after a random dwell time round(N(mu, s^2)) >= 1, as in the original notebook.
                       This one simulates fine but has no exact Bayes filter (the renewal times are latent).
    """
    name: str
    sd: float = 1.0
    dwell: Dwell = 1

    @property
    def persistent(self) -> bool:
        return isinstance(self.dwell, (int, float)) and math.isinf(self.dwell)

    @property
    def white(self) -> bool:
        return not isinstance(self.dwell, tuple) and not self.persistent and int(self.dwell) == 1

    @property
    def deterministic_schedule(self) -> bool:
        return not isinstance(self.dwell, tuple)

    def renews_at(self, t: int) -> bool:
        """True if this term is redrawn at step t >= 1 (t = 0 is always a fresh draw). Deterministic schedules only."""
        if self.persistent:
            return False
        if isinstance(self.dwell, tuple):
            raise ValueError(f"{self.name} has a random dwell time; renewal times are not known in advance")
        return t % int(self.dwell) == 0

    def __post_init__(self):
        if self.sd < 0:
            raise ValueError(f"{self.name}: sd must be non-negative")
        if isinstance(self.dwell, tuple):
            if len(self.dwell) != 2:
                raise ValueError(f"{self.name}: random dwell must be (mean, sd)")
        elif not math.isinf(self.dwell) and (int(self.dwell) != self.dwell or self.dwell < 1):
            raise ValueError(f"{self.name}: dwell must be a positive integer, math.inf or (mean, sd)")


# ============================================================================================
# Mechanisms
# ============================================================================================
class Mechanism:
    """f_i(Pa(V_i), U). Subclasses evaluate on numpy arrays (one entry per parallel episode)."""
    parents: Tuple[str, ...] = ()
    noise: Tuple[str, ...] = ()
    is_linear: bool = False

    def __call__(self, pa: Mapping[str, np.ndarray], u: Mapping[str, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def label(self, node: str) -> str:
        return f"{node} = f({', '.join(self.parents + self.noise)})"


class Linear(Mechanism):
    """V = intercept + sum_p w_p * Pa_p + sum_e b_e * U_e. Evaluated left to right in declaration order."""
    is_linear = True

    def __init__(self, parents: Optional[Mapping[str, float]] = None, noise: Optional[Mapping[str, float]] = None,
                 intercept: float = 0.0):
        self.weights = dict(parents or {})
        self.noise_weights = dict(noise or {})
        self.intercept = float(intercept)
        self.parents = tuple(self.weights)
        self.noise = tuple(self.noise_weights)

    def __call__(self, pa, u):
        out = self.intercept
        for p, w in self.weights.items():
            out = out + w * pa[p]
        for e, b in self.noise_weights.items():
            out = out + b * u[e]
        return out

    def label(self, node: str) -> str:
        terms = ([(self.intercept, "")] if self.intercept else []) + [(w, f"*{p}") for p, w in self.weights.items()] \
            + [(b, f"*{e}") for e, b in self.noise_weights.items()]
        if not terms:
            return f"{node} = 0"
        out = ""
        for i, (c, name) in enumerate(terms):
            mag = f"{abs(c):g}" + name if (abs(c) != 1 or not name) else name[1:]
            out += (("-" if c < 0 else "") + mag) if i == 0 else ((" - " if c < 0 else " + ") + mag)
        return f"{node} = {out}"


def Constant(value: float) -> Linear:
    """Hard intervention do(V = value)."""
    return Linear(intercept=value)


class Polynomial(Mechanism):
    """V = intercept + sum_p (w_p * Pa_p + c_p * Pa_p^degree) + sum_e b_e * U_e. Nonlinear: simulation only."""

    def __init__(self, linear: Mapping[str, float], poly: Mapping[str, float], degree: int = 2,
                 noise: Optional[Mapping[str, float]] = None, intercept: float = 0.0):
        self.lin, self.poly, self.degree = dict(linear), dict(poly), int(degree)
        self.noise_weights = dict(noise or {})
        self.intercept = float(intercept)
        self.parents = tuple(dict.fromkeys(list(self.lin) + list(self.poly)))
        self.noise = tuple(self.noise_weights)

    def __call__(self, pa, u):
        out = self.intercept
        for p in self.parents:
            out = out + self.lin.get(p, 0.0) * pa[p] + self.poly.get(p, 0.0) * pa[p] ** self.degree
        for e, b in self.noise_weights.items():
            out = out + b * u[e]
        return out

    def label(self, node: str) -> str:
        terms = [f"{self.lin.get(p, 0.0):+.2f}*{p} {self.poly.get(p, 0.0):+.2f}*{p}^{self.degree}" for p in self.parents]
        return f"{node} = " + " ".join(terms + [f"+{e}" for e in self.noise])


class Custom(Mechanism):
    """A custom mechanism, either a Python callable fn(pa, u) or a formula string such as "np.tanh(W) + 0.5*u".

    In a formula, parents are referred to by name, `u` is the node's own exogenous term (the first entry of
    `noise`), other exogenous terms by their names, and numpy as `np`. Formulas are parsed with a small
    whitelisted evaluator (arithmetic and numpy functions only), not with eval.
    """

    def __init__(self, expr: Union[str, Callable], parents: Sequence[str], noise: Sequence[str] = ()):
        self.parents, self.noise = tuple(parents), tuple(noise)
        self.expr = expr
        if isinstance(expr, str):
            self._tree = ast.parse(expr, mode="eval")
            _check_formula(self._tree, allowed_names=set(self.parents) | set(self.noise) | {"u", "np"})

    def __call__(self, pa, u):
        if callable(self.expr):
            return self.expr(pa, u)
        env = dict(pa)
        env.update({e: u[e] for e in self.noise})
        if self.noise:
            env["u"] = u[self.noise[0]]
        return _eval_formula(self._tree.body, env)

    def label(self, node: str) -> str:
        return f"{node} = {self.expr}" if isinstance(self.expr, str) else super().label(node)


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow}
_UNOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_NP_FUNCS = {"tanh", "sin", "cos", "exp", "log", "log1p", "sqrt", "abs", "maximum", "minimum", "clip", "sign",
             "where", "sigmoid"}


def _check_formula(tree, allowed_names):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError(f"unknown name {node.id!r} in formula; allowed: {sorted(allowed_names)}")
        if isinstance(node, ast.Attribute) and not (isinstance(node.value, ast.Name) and node.value.id == "np"
                                                    and node.attr in _NP_FUNCS):
            raise ValueError(f"only np.<{', '.join(sorted(_NP_FUNCS))}> may be called in a formula")
        if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Call,
                                 ast.Attribute, ast.Load, ast.operator, ast.unaryop, ast.Compare, ast.cmpop)):
            raise ValueError(f"formula element {type(node).__name__} is not allowed")


def _eval_formula(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_eval_formula(node.left, env), _eval_formula(node.right, env))
    if isinstance(node, ast.UnaryOp):
        return _UNOPS[type(node.op)](_eval_formula(node.operand, env))
    if isinstance(node, ast.Compare):
        ops = {ast.Gt: np.greater, ast.Lt: np.less, ast.GtE: np.greater_equal, ast.LtE: np.less_equal}
        return ops[type(node.ops[0])](_eval_formula(node.left, env), _eval_formula(node.comparators[0], env))
    if isinstance(node, ast.Call):
        name = node.func.attr
        args = [_eval_formula(a, env) for a in node.args]
        if name == "sigmoid":
            return 1.0 / (1.0 + np.exp(-args[0]))
        return getattr(np, name)(*args)
    raise ValueError(f"cannot evaluate {ast.dump(node)}")


# ============================================================================================
# World
# ============================================================================================
@dataclass
class ReducedForm:
    """Every node as an affine map of (exogenous state z, actions a): V = alpha . z + gamma . a + delta."""
    alpha: Dict[str, np.ndarray]   # node -> (E,)
    gamma: Dict[str, np.ndarray]   # node -> (n_actions,)
    delta: Dict[str, float]


@dataclass
class World:
    """A full task: SCM, roles, tiers, shift family, action grid, horizon and (optional) setpoints."""
    nodes: List[str]
    mechanisms: Dict[str, Mechanism]
    exogenous: List[Exogenous]
    action_nodes: List[str]
    target: str
    tiers: Dict[str, List[str]]
    shifts: Dict[str, Dict[str, Mechanism]] = field(default_factory=lambda: {"none": {}})
    action_grid: np.ndarray = field(default_factory=lambda: np.round(np.arange(-6.0, 6.0001, 0.5), 1))
    steps: int = 6
    goals: Optional[np.ndarray] = None          # setpoints y* drawn per episode in goal mode
    setpoint: float = 0.0                       # y* when not in goal mode
    passive_action: float = 0.0                 # actuator value at t = 0, before the first decision
    display: Optional[Dict[str, str]] = None    # names shown in prompts (anonymised by default)
    latent: Optional[str] = None                # hidden node used for probes and the prompt bank
    name: str = "world"
    reference_heuristics: Dict[str, Callable] = field(default_factory=dict)   # name -> policy(rollout) -> grid idx
    base_policy_label: Optional[str] = None
    description: str = ""

    def __post_init__(self):
        self.action_grid = np.asarray(self.action_grid, dtype=float)
        if len(self.action_grid) > 26:
            raise ValueError("the text interface maps actions to letters A..Z, so at most 26 grid points")
        self.exo_index = {e.name: i for i, e in enumerate(self.exogenous)}
        if len(self.exo_index) != len(self.exogenous):
            raise ValueError("exogenous names must be unique")
        missing = [v for v in self.nodes if v not in self.action_nodes and v not in self.mechanisms]
        if missing:
            raise ValueError(f"nodes without a mechanism: {missing}")
        for v in self.action_nodes:
            if v in self.mechanisms:
                raise ValueError(f"action node {v} is set by the agent and must not have a mechanism")
        if not self.shifts:
            self.shifts = {"none": {}}
        self.base_shift = next(iter(self.shifts))
        self._graphs = {s: self._graph(s) for s in self.shifts}
        self.topo = {s: list(nx.topological_sort(g)) for s, g in self._graphs.items()}
        self.G = self._graphs[self.base_shift]
        for tier, obs in self.tiers.items():
            O, A = set(obs), set(self.action_nodes)
            if not O <= set(self.nodes):
                raise ValueError(f"tier {tier}: observed nodes must be a subset of V")
            if not A <= O:
                raise ValueError(f"tier {tier}: action nodes A must be a subset of O (the agent sees its own actions)")
            if self.target not in O - A:
                raise ValueError(f"tier {tier}: target Y must be in O \\ A")
        if self.display is None:
            self.display = {v: v for v in self.nodes}
        if self.latent is None:
            hidden = [v for v in self.nodes if not all(v in o for o in self.tiers.values())]
            self.latent = hidden[0] if hidden else None
        if self.goals is not None:
            self.goals = np.asarray(self.goals, dtype=float)
        if self.base_policy_label is None:
            self.base_policy_label = f"{self.base_shift}-only Bayes (best uncertified)"
        self._rf_cache: Dict[str, Optional[ReducedForm]] = {}

    # ---- structure -----------------------------------------------------------------------
    def mechanism(self, node: str, shift: str) -> Mechanism:
        return self.shifts[shift].get(node, self.mechanisms.get(node))

    def _graph(self, shift: str) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for v in self.nodes:
            if v in self.action_nodes:
                continue
            m = self.mechanism(v, shift)
            for p in m.parents:
                if p not in self.nodes:
                    raise ValueError(f"{v}: unknown parent {p}")
                g.add_edge(p, v)
            for e in m.noise:
                if e not in self.exo_index:
                    raise ValueError(f"{v}: unknown exogenous term {e}")
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError(f"graph under shift {shift!r} has a cycle: {list(nx.simple_cycles(g))}")
        return g

    def edges(self, shift: Optional[str] = None) -> List[Tuple[str, str]]:
        return list(self._graphs[shift or self.base_shift].edges())

    def hidden(self, tier: str) -> List[str]:
        return [v for v in self.nodes if v not in self.tiers[tier]]

    def observed_signals(self, tier: str) -> List[str]:
        """Observed nodes that carry information (everything observed except the agent's own actions)."""
        return [v for v in self.tiers[tier] if v not in self.action_nodes]

    # ---- simulation ----------------------------------------------------------------------
    def forward(self, shift: str, u: Mapping[str, np.ndarray], actions: Mapping[str, np.ndarray],
                do: Optional[Mapping[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
        """Evaluate every node in topological order under `shift`, with actions set by do(A = a) and, optionally,
        experimenter interventions do(X = x) on other nodes (values broadcast over episodes)."""
        vals: Dict[str, np.ndarray] = {}
        do = do or {}
        for v in self.topo[shift]:
            if v in self.action_nodes:
                vals[v] = actions[v]
            elif v in do:
                vals[v] = np.broadcast_to(np.asarray(do[v], dtype=float), np.shape(actions[self.action_nodes[0]])).copy()
            else:
                m = self.mechanism(v, shift)
                vals[v] = m({p: vals[p] for p in m.parents}, u)
        return vals

    # ---- exactness -----------------------------------------------------------------------
    def is_linear_gaussian(self, shift: Optional[str] = None) -> bool:
        shifts = [shift] if shift else list(self.shifts)
        mech_ok = all(self.mechanism(v, s).is_linear for s in shifts for v in self.nodes if v not in self.action_nodes)
        return mech_ok and all(e.deterministic_schedule for e in self.exogenous)

    def reduced_form(self, shift: str) -> ReducedForm:
        """Affine map of every node in (z, a) under `shift`. Only defined for linear mechanisms."""
        if shift in self._rf_cache:
            return self._rf_cache[shift]
        if not all(self.mechanism(v, shift).is_linear for v in self.nodes if v not in self.action_nodes):
            raise NotImplementedError(f"shift {shift!r} has nonlinear mechanisms: no exact filter (a particle filter "
                                      f"would be needed)")
        E, nA = len(self.exogenous), len(self.action_nodes)
        al, ga, de = {}, {}, {}
        for v in self.topo[shift]:
            if v in self.action_nodes:
                al[v], ga[v], de[v] = np.zeros(E), np.eye(nA)[self.action_nodes.index(v)], 0.0
                continue
            m = self.mechanism(v, shift)
            a_, g_, d_ = np.zeros(E), np.zeros(nA), m.intercept
            for p, w in m.weights.items():
                a_, g_, d_ = a_ + w * al[p], g_ + w * ga[p], d_ + w * de[p]
            for e, b in m.noise_weights.items():
                a_[self.exo_index[e]] += b
            al[v], ga[v], de[v] = a_, g_, d_
        rf = ReducedForm(al, ga, de)
        self._rf_cache[shift] = rf
        return rf

    # ---- presentation --------------------------------------------------------------------
    def summary(self) -> str:
        lines = [f"World {self.name!r}: {len(self.nodes)} nodes, {len(self.exogenous)} exogenous terms, "
                 f"{len(self.shifts)} shifts, {self.steps} decisions per episode"]
        lines.append("  mechanisms (" + self.base_shift + "):")
        for v in self.topo[self.base_shift]:
            lines.append("    " + (f"{v} = agent's action" if v in self.action_nodes else self.mechanisms[v].label(v)))
        lines.append("  exogenous: " + ", ".join(
            f"{e.name}~N(0,{e.sd:g}^2) dwell={'episode' if e.persistent else e.dwell}" for e in self.exogenous))
        for s, ch in self.shifts.items():
            if ch:
                lines.append(f"  shift {s}: " + "; ".join(m.label(v) for v, m in ch.items()))
        for t, o in self.tiers.items():
            lines.append(f"  tier {t}: O = {{{', '.join(o)}}}, hidden = {{{', '.join(self.hidden(t))}}}")
        lines.append(f"  actions A = {self.action_nodes} on a {len(self.action_grid)}-point grid "
                     f"[{self.action_grid[0]:g}, {self.action_grid[-1]:g}]; target Y = {self.target}")
        return "\n".join(lines)
