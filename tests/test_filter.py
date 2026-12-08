"""The exact filter agrees with brute-force Gaussian conditioning, and pi*_O is the best grid action."""
import math

import numpy as np

from causal_worlds import Exogenous, Linear, Rollout, ShiftFilter, World, lcw_pilot_v2
from causal_worlds.simulator import EnvBatch


def _brute_force_posterior_mean_W(world, shift, tier, env, actions_hist, upto):
    """E[W | all signals up to step `upto`] by stacking every exogenous draw into one Gaussian vector."""
    T = upto + 1
    names = []
    for e in world.exogenous:
        names += [(e.name, None)] if e.persistent else [(e.name, t) for t in range(T)]
    idx = {nm: i for i, nm in enumerate(names)}
    sd = np.array([next(e.sd for e in world.exogenous if e.name == nm[0]) for nm in names])
    rf = world.reduced_form(shift)
    rows, ys = [], []
    for t in range(T):
        a = world.passive_action if t == 0 else world.action_grid[actions_hist[t - 1]]
        for v in world.observed_signals(tier):
            row = np.zeros(len(names))
            for i, e in enumerate(world.exogenous):
                if rf.alpha[v][i]:
                    row[idx[(e.name, None if e.persistent else t)]] += rf.alpha[v][i]
            rows.append(row)
            z = np.array([env.U[nm][0] if c is None else env.U[nm][0, c] for nm, c in names])
            ys.append(row @ z)   # observation minus its known part (action effect and intercept)
    H = np.array(rows)
    Sz = np.diag(sd ** 2)
    S = H @ Sz @ H.T
    w_row = np.zeros(len(names)); w_row[idx[("U_W", None)]] = 1.0
    mean_UW = w_row @ Sz @ H.T @ np.linalg.solve(S, np.array(ys))
    return rf.delta["W"] + mean_UW


def test_kalman_matches_brute_force():
    world = lcw_pilot_v2()
    rng = np.random.default_rng(0)
    for shift in world.shifts:
        for seed in range(5):
            r = Rollout(world, "partial", shift, 1, seed)
            acts = []
            for k in range(world.steps):
                a = rng.integers(0, len(world.action_grid), 1)
                acts.append(int(a[0]))
                r.step(a)
                bf = _brute_force_posterior_mean_W(world, shift, "partial", r.env, acts, k + 1)
                np.testing.assert_allclose(r.mu_known()[0], bf, atol=1e-9)


def test_shift_posterior_is_a_distribution_and_identifies_the_shift():
    world = lcw_pilot_v2()
    for j, shift in enumerate(world.shifts):
        r = Rollout(world, "partial", shift, 400, 1)
        for _ in range(world.steps):
            r.step(r.a_star())
        p = r.f_O.posterior_shift()
        np.testing.assert_allclose(p.sum(1), 1.0)
        # after six decisions the posterior puts more mass on the true shift than the uniform prior (0.25) does;
        # identification is only partial (e.g. a flipped proxy looks unflipped when W is near zero)
        assert p[:, j].mean() > 0.3


def test_pi_star_is_best_grid_action_in_expectation():
    """Expected squared error of every grid action, by Monte Carlo over the exact posterior: pi*_O is the argmin."""
    world = lcw_pilot_v2()
    r = Rollout(world, "partial", "s2_proxy_flipped", 50, 3)
    for _ in range(3):
        r.step(r.a_star())
    a_star = r.a_star()
    # E[(T - 0)^2 | h, a] = (2 E[W|h] - a)^2 + const for each hypothesis; mixture over hypotheses
    p = r.f_O.posterior_shift()
    mus = np.stack([r.f_O.rf[k].delta["W"] + r.f_O.m[k][:, 0] for k in r.f_O.hyps], 1)
    cost = (p[:, :, None] * (2 * mus[:, :, None] - world.action_grid[None, None, :]) ** 2).sum(1)
    assert np.array_equal(cost.argmin(1), a_star)


def test_point_mass_observation_dominates():
    """A hard intervention do(F = c) makes F a point mass; seeing exactly c identifies that shift."""
    from causal_worlds import hvac_periodic
    world = hvac_periodic()
    for j, shift in enumerate(world.shifts):
        r = Rollout(world, "partial", shift, 20, 0)
        p = r.f_O.posterior_shift()
        assert (p.argmax(1) == j).all()


def test_periodic_dwell_renews_the_latent():
    world = World(nodes=["W", "C", "T"], mechanisms={"W": Linear({}, {"U_W": 1}), "T": Linear({"W": 1, "C": -1}, {"U_T": 1})},
                  exogenous=[Exogenous("U_W", 1.0, 3), Exogenous("U_T", 0.1, 1)], action_nodes=["C"], target="T",
                  tiers={"partial": ["C", "T"]}, steps=6)
    env = EnvBatch(world, "none", 2, 0)
    w = env.U["U_W"]
    assert np.array_equal(w[:, 0], w[:, 2]) and not np.array_equal(w[:, 2], w[:, 3])
    f = ShiftFilter(world, ["none"], "partial", 2)
    f.observe(env.reset())
    f.observe(env.step(np.zeros(2)))
    f.observe(env.step(np.zeros(2)))
    a, _ = f.optimum(np.zeros(2))           # next step (t = 3) renews W: the best guess is the prior mean
    np.testing.assert_allclose(a, 0.0, atol=1e-12)
