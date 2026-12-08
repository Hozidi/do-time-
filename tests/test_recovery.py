"""Black-box CBN recovery: a Bayes-optimal agent yields the true target mechanism; shortcut agents do not."""
import numpy as np
import pytest

from causal_worlds import lcw_pilot_v2, recover_cbn, reference_policies, true_effects
from causal_worlds.studio import random_world

W = lcw_pilot_v2()
P = reference_policies(W)


def test_ground_truth_effects():
    t = true_effects(W)
    assert t["gamma"] == pytest.approx(-1.0) and t["parents"] == ["C", "W"] and t["ancestors"] == ["C", "W"]
    assert t["direct"]["W"] == pytest.approx(2.0) and t["direct"]["F"] == pytest.approx(0.0, abs=1e-9)
    assert t["total"]["W"] == pytest.approx(2.0) and t["total"]["F"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("tier", ["partial", "full"])
def test_bayes_optimal_agent_recovers_the_mechanism(tier):
    res = recover_cbn(W, P["pi*_O (Bayes filter over Sigma)"], tier)
    assert res["SHD"] == 0 and res["exact_graph_recovered"]
    assert res["gamma_hat"] == pytest.approx(-1.0, abs=0.05)
    assert res["param_l2_error"] < 0.3          # partial: Bayesian shrinkage of the W estimate, about 1.84 vs 2


@pytest.mark.parametrize("name", ["F shortcut (2F/1.5)", "s0-only Bayes (best uncertified)"])
def test_shortcut_agents_get_the_wrong_graph(name):
    res = recover_cbn(W, P[name], "partial")
    assert "F" in res["parents_hat"] and "W" not in res["parents_hat"] and res["SHD"] == 2


def test_recovery_and_gate_are_different_checks():
    """The model-free feedback rule encodes the right mean mechanism (SHD 0) yet fails the gate (it is noisy)."""
    res = recover_cbn(W, P["feedback on T only (no model)"], "partial")
    assert res["SHD"] == 0


def test_without_goals_effects_are_in_action_units():
    res = recover_cbn(W, P["pi*_O (Bayes filter over Sigma)"], "partial", goal=False)
    assert res["gamma_hat"] is None and res["parents_hat"] == ["W"] and res["SHD"] == 0


def test_random_world_with_full_observability():
    w = random_world(7, max_fan_in=2, n_hidden=1, seed=5)
    res = recover_cbn(w, reference_policies(w)["pi*_O (Bayes filter over Sigma)"], "full", tau=0.25)
    assert res["SHD"] == 0
    np.testing.assert_allclose([res["direct_hat"][k] for k in res["direct_true"]],
                               [res["direct_true"][k] for k in res["direct_true"]], atol=0.15)
