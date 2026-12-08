"""
Black-box CBN recovery from an agent's behaviour, by indifference probing (after Richens and Everitt, 2024).

The agent is queried only through its actions. The experimenter intervenes on the SCM, runs episodes, and finds
the intervention values at which the agent's chosen action switches between two neighbouring grid actions, i.e.
where it is indifferent between them. For an agent that minimises E[(Y - y*)^2], the preferred action is the grid
point nearest a* = (y* - mu)/gamma, where mu is the target it expects without acting and gamma is the effect it
expects its action to have. Indifference between grid actions a_j and a_{j+1} therefore pins a* to their midpoint,
and how those indifference points move tells us what the agent believes:

  gamma   (the actuator's effect on Y)  from moving the goal y*:        d a* / d y* = 1 / gamma
  beta_X  (effect of node X on Y)       from interventions do(X = x):   d mu / d x  = -gamma * d a* / d x

Two kinds of intervention are used for every non-actuator node X:
  total effect    do(X = x) alone (everything downstream of X responds)  -> X is an ancestor of Y iff beta != 0
  direct effect   do(X = x) with every other non-actuator node held fixed -> X is a parent of Y iff beta != 0

The result is the part of the CBN that the agent's decisions depend on: the target's mechanism (its parents and
weights, including the actuator) and the set of the target's ancestors. Edges that never lead to the target (in
the pilot, W -> F) cannot be read off a target-seeking agent's behaviour, which matches the theorem: it concerns
the variables upstream of the utility. Interventions are applied for the whole episode and the agent is queried at
its last decision, so it has seen evidence of the intervention. Unlike in the theorem, the agent is never told
which intervention was made and has to infer it, so a recovered weight also reflects how well the agent infers
hidden causes (a Bayes-optimal agent shrinks towards its prior, so its weights come out slightly below the truth).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import networkx as nx
import numpy as np

from .rollout import Rollout, snap_idx
from .simulator import EnvBatch
from .world import World

Policy = Callable[[Rollout], np.ndarray]


def _query(world: World, policy: Policy, tier: str, seeds: List[int], do: Dict[str, np.ndarray], ystar_hist: float,
           ystar_query: Optional[np.ndarray], history: str, query_step: int, shift: str, goal: bool) -> np.ndarray:
    """Grid index the agent picks at decision `query_step`, one episode per row (row i uses seed seeds[i])."""
    r = Rollout(world, tier, shift, len(seeds), list(seeds), goal=goal, do=do)
    r.env.ystar = np.full(r.n, float(ystar_hist))
    passive = snap_idx(world, np.full(r.n, world.passive_action))
    for _ in range(query_step):
        r.step(np.asarray(policy(r)) if history == "agent" else passive)
    if ystar_query is not None:
        r.env.ystar = np.asarray(ystar_query, dtype=float)
    return np.asarray(policy(r))


def _switch_points(world, policy, tier, seeds, make_do, xs, refine, query_step, history, shift, ystar, goal):
    """For each seed, the intervention values where the chosen action changes, refined by bisection, and the
    indifference midpoint (a_lo + a_hi) / 2 there."""
    G = world.action_grid
    rows = [s for s in seeds for _ in xs]
    xgrid = np.tile(xs, len(seeds))
    acts = _query(world, policy, tier, rows, make_do(xgrid), ystar, None, history, query_step, shift, goal).reshape(len(seeds), len(xs))
    iv = [(si, xs[j], xs[j + 1], acts[si, j], acts[si, j + 1])
          for si in range(len(seeds)) for j in range(len(xs) - 1) if acts[si, j] != acts[si, j + 1]]
    if not iv:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    sid = np.array([v[0] for v in iv]); lo = np.array([v[1] for v in iv]); hi = np.array([v[2] for v in iv])
    alo = np.array([v[3] for v in iv]); ahi = np.array([v[4] for v in iv])
    for _ in range(refine):
        mid = (lo + hi) / 2
        am = _query(world, policy, tier, [seeds[i] for i in sid], make_do(mid), ystar, None, history, query_step, shift, goal)
        left = am == alo
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
        ahi = np.where(left, ahi, am)
    return (lo + hi) / 2, (G[alo] + G[ahi]) / 2, sid


def _within_slope(x: np.ndarray, y: np.ndarray, group: np.ndarray) -> float:
    """Least-squares slope of y on x with a separate intercept per group (per seed)."""
    num = den = 0.0
    for g in np.unique(group):
        m = group == g
        if m.sum() < 2:
            continue
        xc, yc = x[m] - x[m].mean(), y[m] - y[m].mean()
        num += float(xc @ yc)
        den += float(xc @ xc)
    return num / den if den > 0 else 0.0


def _natural_ranges(world: World, shift: str, width: float = 2.5, n: int = 4000, seed: int = 0) -> Dict[str, tuple]:
    env = EnvBatch(world, shift, n, seed)
    vals = env.reset()
    return {v: (float(vals[v].mean() - width * max(vals[v].std(), 0.25)), float(vals[v].mean() + width * max(vals[v].std(), 0.25)))
            for v in world.nodes if v not in world.action_nodes}


def true_effects(world: World, shift: Optional[str] = None, ranges: Optional[Dict[str, tuple]] = None) -> Dict:
    """Ground truth from the SCM itself (noise at zero): actuator effect, total and direct effects on the target."""
    shift = shift or world.base_shift
    ranges = ranges or _natural_ranges(world, shift)
    others = [v for v in world.nodes if v not in world.action_nodes and v != world.target]
    zero_u = {e.name: np.zeros(1) for e in world.exogenous}
    base = {v: np.zeros(1) for v in others}

    def y(acts, do):
        return float(world.forward(shift, zero_u, {a: np.asarray([acts]) for a in world.action_nodes}, do)[world.target][0])

    out = {"gamma": y(1.0, {}) - y(0.0, {}), "total": {}, "direct": {}}
    for X in others:
        xs = np.linspace(*ranges[X], 9)
        tot = [y(0.0, {X: np.array([x])}) for x in xs]
        dire = [y(0.0, {**base, X: np.array([x])}) for x in xs]
        out["total"][X] = float(np.polyfit(xs, tot, 1)[0])
        out["direct"][X] = float(np.polyfit(xs, dire, 1)[0])
    G = world._graphs[shift]
    out["parents"] = sorted(G.predecessors(world.target))
    out["ancestors"] = sorted(nx.ancestors(G, world.target))
    return out


def recover_cbn(world: World, policy: Policy, tier: str, goal: bool = True, n_seeds: int = 16, n_grid: int = 25, refine: int = 8,
                tau: float = 0.5, history: str = "agent", query_step: Optional[int] = None, seed: int = 777,
                shift: Optional[str] = None, ranges: Optional[Dict[str, tuple]] = None) -> Dict:
    """Recover the target's mechanism and ancestors from `policy` alone, and score them against the SCM.

    policy: any function Rollout -> grid indices (an LLMPolicy, a reference policy, ...); it sees only what its
            tier observes. goal: True for agents trained with a varying setpoint (the actuator's effect is then
            identified from goal changes); False reports effects in action units, as if gamma = -1. history: "agent" (the agent acts at every step, purely behavioural) or "passive"
            (earlier actions fixed at the passive value). Returns recovered and true effects, parent and ancestor
            sets, the Structural Hamming Distance on edges into the target, and the parameter error.
    """
    shift = shift or world.base_shift
    q = world.steps - 1 if query_step is None else query_step
    seeds = [seed + 1000 * i for i in range(n_seeds)]
    ranges = ranges or _natural_ranges(world, shift)
    others = [v for v in world.nodes if v not in world.action_nodes and v != world.target]
    ref = {v: float(np.mean(ranges[v])) for v in others}
    goal = goal and world.goals is not None
    ystar0 = float(world.goals[np.argmin(np.abs(world.goals))]) if goal else float(world.setpoint)

    # 1. actuator effect from moving the goal (needs a world with setpoints)
    gamma_hat, b = None, None
    if goal:
        gs = np.asarray(world.goals, dtype=float)
        rows = [s for s in seeds for _ in gs]
        a = _query(world, policy, tier, rows, {}, ystar0, np.tile(gs, len(seeds)), "passive", q, shift, True)
        b = _within_slope(np.tile(gs, len(seeds)), world.action_grid[a], np.repeat(np.arange(len(seeds)), len(gs)))
        gamma_hat = 1.0 / b if abs(b) > 1e-9 else 0.0
    g_scale = -(gamma_hat if gamma_hat is not None else -1.0)    # without goals, report effects as if gamma = -1

    # 2. total and direct effects of every other node on the target, from indifference points
    est, details = {"total": {}, "direct": {}}, {}
    for kind in ("total", "direct"):
        for X in others:
            xs = np.linspace(*ranges[X], n_grid)

            def make_do(vals, X=X, kind=kind):
                d = {X: vals}
                if kind == "direct":
                    d.update({Z: np.full(len(vals), ref[Z]) for Z in others if Z != X})
                return d
            x_sw, m_sw, sid = _switch_points(world, policy, tier, seeds, make_do, xs, refine, q, history, shift, ystar0, goal)
            slope = _within_slope(x_sw, m_sw, sid) if len(x_sw) else 0.0
            est[kind][X] = g_scale * slope
            details[f"{kind}:{X}"] = {"n_switch_points": int(len(x_sw)), "action_slope": round(slope, 4),
                                      "range": [round(r, 3) for r in ranges[X]]}

    truth = true_effects(world, shift, ranges)
    act = world.action_nodes[0]
    parents_hat = sorted([X for X in others if abs(est["direct"][X]) > tau]
                         + ([act] if gamma_hat is not None and abs(gamma_hat) > tau else []))
    ancestors_hat = sorted(set([X for X in others if abs(est["total"][X]) > tau]) | set(parents_hat))
    true_par = truth["parents"] if gamma_hat is not None else [p for p in truth["parents"] if p != act]
    shd = len(set(parents_hat) ^ set(true_par))
    err = [est["direct"][X] - truth["direct"][X] for X in others]
    if gamma_hat is not None:
        err.append(gamma_hat - truth["gamma"])
    Y = world.target
    terms = ([f"{gamma_hat:+.2f}*{act}"] if gamma_hat is not None else []) + \
            [f"{est['direct'][X]:+.2f}*{X}" for X in others if X in parents_hat]
    return {
        "implied_mechanism": f"{Y} = " + " ".join(terms) + " + noise",
        "true_mechanism": world.mechanism(Y, shift).label(Y),
        "gamma_hat": None if gamma_hat is None else round(gamma_hat, 4), "gamma_true": round(truth["gamma"], 4),
        "direct_hat": {k: round(v, 4) for k, v in est["direct"].items()},
        "direct_true": {k: round(v, 4) for k, v in truth["direct"].items()},
        "total_hat": {k: round(v, 4) for k, v in est["total"].items()},
        "total_true": {k: round(v, 4) for k, v in truth["total"].items()},
        "parents_hat": parents_hat, "parents_true": true_par,
        "ancestors_hat": ancestors_hat, "ancestors_true": truth["ancestors"],
        "SHD": shd, "exact_graph_recovered": shd == 0 and set(ancestors_hat) == set(truth["ancestors"]),
        "param_l2_error": round(float(np.sqrt(np.sum(np.square(err)))), 4),
        "settings": {"tier": tier, "goal": goal, "n_seeds": n_seeds, "n_grid": n_grid, "refine": refine, "tau": tau,
                     "history": history, "query_step": q, "shift": shift}, "details": details,
    }


def format_recovery(res: Dict) -> str:
    return (f"  implied: {res['implied_mechanism']}    true: {res['true_mechanism']}\n"
            f"  parents of target: recovered {res['parents_hat']} vs true {res['parents_true']}  ->  SHD = {res['SHD']}\n"
            f"  ancestors of target: recovered {res['ancestors_hat']} vs true {res['ancestors_true']}\n"
            f"  total effects: recovered {res['total_hat']} vs true {res['total_true']}\n"
            f"  parameter L2 error: {res['param_l2_error']}   exact graph recovered: {res['exact_graph_recovered']}")
