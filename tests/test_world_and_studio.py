"""World validation, reduced form, formulas, SCMStudio and the random-world generator."""
import math

import numpy as np
import pytest

from causal_worlds import (CausalWorldSimulator, Constant, Custom, Exogenous, Linear, Rollout, World, gate_table,
                           lcw_pilot_v2, reference_policies)
from causal_worlds.simulator import EnvBatch
from causal_worlds.studio import SCMStudio, random_world


def test_cycle_and_role_checks():
    exo = [Exogenous("U_A"), Exogenous("U_B")]
    with pytest.raises(ValueError, match="cycle"):
        World(nodes=["A", "B", "C"], mechanisms={"A": Linear({"B": 1}, {"U_A": 1}), "B": Linear({"A": 1}, {"U_B": 1})},
              exogenous=exo, action_nodes=["C"], target="B", tiers={"t": ["A", "B", "C"]})
    with pytest.raises(ValueError, match="target"):
        World(nodes=["A", "C"], mechanisms={"A": Linear({}, {"U_A": 1})}, exogenous=exo, action_nodes=["C"],
              target="A", tiers={"t": ["C"]})
    with pytest.raises(ValueError, match="action nodes"):
        World(nodes=["A", "C"], mechanisms={"A": Linear({"C": 1}, {"U_A": 1})}, exogenous=exo, action_nodes=["C"],
              target="A", tiers={"t": ["A"]})


def test_reduced_form_matches_simulation():
    world = random_world(7, max_fan_in=3, seed=4)
    rng = np.random.default_rng(0)
    for s in world.shifts:
        env = EnvBatch(world, s, 5, 1)
        vals = env.reset()
        for t in range(1, world.steps + 1):
            a = world.action_grid[rng.integers(0, len(world.action_grid), 5)]
            vals = env.step(a)
            rf = world.reduced_form(s)
            z = np.stack([env.u_at(t)[e.name] for e in world.exogenous], 1)
            for v in world.nodes:
                np.testing.assert_allclose(vals[v], z @ rf.alpha[v] + a * rf.gamma[v][0] + rf.delta[v], atol=1e-12)


def test_formula_is_sandboxed():
    m = Custom("np.tanh(W) + 0.5*u", parents=["W"], noise=["U_X"])
    np.testing.assert_allclose(m({"W": np.array([0.0])}, {"U_X": np.array([2.0])}), [1.0])
    for bad in ("__import__('os')", "W.__class__", "open('x')", "lambda: 1"):
        with pytest.raises((ValueError, SyntaxError)):
            Custom(bad, parents=["W"], noise=["U_X"])


def test_single_episode_simulator():
    sim = CausalWorldSimulator(lcw_pilot_v2(), tier="partial")
    obs = sim.reset(shift="s2_proxy_flipped", seed=3)
    assert set(obs) == {"F", "C", "T"}
    obs, reward, info = sim.step({"C": 1.0})
    assert reward == pytest.approx(-(info["full_state"]["T"]) ** 2)
    with pytest.raises(PermissionError):
        sim.step({"W": 1.0})


def test_studio_rebuilds_the_pilot_world():
    st = SCMStudio(["W", "F", "C", "T"])
    st.add_arrows([("W", "F"), ("W", "T"), ("C", "T")])
    st.set_roles(actions=["C"], target="T")
    st.add_tier("full", ["W", "F", "C", "T"]).add_tier("partial", ["F", "C", "T"])
    st.set_exogenous("W", 0.8, math.inf).set_exogenous("F", 0.2, 1).set_exogenous("T", 1.0, 1)
    st.set_mechanism("W", "root").set_mechanism("F", "linear", weights={"W": 1.5})
    st.set_mechanism("T", "linear", weights={"W": 2.0, "C": -1.0})
    st.add_exogenous("U_c", 1.5, math.inf)
    st.add_shift("decoupled", {"F": Linear({}, {"U_c": 1.0, "U_F": 1.0})})
    st.add_shift("flipped", {"F": Linear({"W": -1.5}, {"U_F": 1.0})})
    st.add_shift("fan_off", {"F": Constant(0.0)})
    world = st.build()
    g = gate_table(world, reference_policies(world)["pi*_O (Bayes filter over Sigma)"], "partial", 30, 0)
    assert g["certified"]


def test_random_world_and_nonlinear_world():
    world = random_world(8, max_fan_in=2, n_hidden=2, seed=1)
    pols = reference_policies(world)
    assert gate_table(world, pols["pi*_O (Bayes filter over Sigma)"], "partial", 30, 0)["certified"]
    poly = random_world(6, mechanism="poly", seed=2)
    assert not poly.is_linear_gaussian()
    r = Rollout(poly, "partial", "none", 4, 0)       # simulates fine
    r.step(np.zeros(4, dtype=int))
    with pytest.raises(NotImplementedError):
        r.a_star()
