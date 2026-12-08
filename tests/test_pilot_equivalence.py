"""The package reproduces reference/pilot.py (the script behind the proposal's figures) on its own world."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
import pilot as P  # noqa: E402

from causal_worlds import Rollout, gate_table, lcw_pilot_v2, reference_policies  # noqa: E402
from causal_worlds import rollout as R  # noqa: E402
from causal_worlds.text import make_prompt_bank, make_sft_data, make_warmup_data  # noqa: E402

W = lcw_pilot_v2()


@pytest.mark.parametrize("tier", ["full", "partial"])
@pytest.mark.parametrize("goal", [False, True])
def test_rollouts_match(tier, goal):
    for s in P.SHIFTS:
        for name, pol in P.REFERENCE_POLICIES.items():
            rp, rm = P.Rollout(tier, s, 200, 7, goal), Rollout(W, tier, s, 200, 7, goal)
            mine = reference_policies(W)[name]
            for _ in range(P.STEPS):
                ap, am = pol(rp), mine(rm)
                assert np.array_equal(ap, am)
                for x, y in ((rp.a_star(), rm.a_star()), (rp.a_known(), rm.a_known()), (rp.a_s0(), rm.a_s0())):
                    assert np.array_equal(x, y)
                np.testing.assert_allclose(P.expected_regret(rp, ap, rp.a_star()), R.expected_regret(rm, am, rm.a_star()),
                                           atol=1e-12)
                np.testing.assert_allclose(rp.mu_O(), rm.mu_O(), atol=1e-12)
                for k in "WFCT":
                    assert np.array_equal(rp.obs[-1][k], rm.obs[-1][k])
                rp.step(ap)
                rm.step(am)


@pytest.mark.parametrize("tier", ["full", "partial"])
def test_gate_tables_match(tier):
    for name in P.REFERENCE_POLICIES:
        gp = P.gate_table(P.REFERENCE_POLICIES[name], tier, 100, 12345, goal=True)
        gm = gate_table(W, reference_policies(W)[name], tier, 100, 12345, goal=True)
        assert gp == gm, name


@pytest.mark.parametrize("tier,teacher,shifts", [("partial", "piO", None), ("full", "piO", None),
                                                 ("partial", "s0", ["s0_none"])])
def test_sft_data_match(tier, teacher, shifts):
    shifts = shifts or list(P.SHIFTS)
    for goal in (False, True):
        a = P.make_sft_data(tier, shifts, teacher, 30, seed=3, goal=goal)
        b = make_sft_data(W, tier, shifts, teacher, 30, seed=3, goal=goal)
        assert a == b


def test_warmup_and_bank_match():
    assert P.make_warmup_data(50, 0, True) == make_warmup_data(W, 50, 0, True)
    assert P.make_warmup_data(50, 0, False) == make_warmup_data(W, 50, 0, False)
    pp, pm = P.make_prompt_bank(True, 8)
    mp, mm = make_prompt_bank(W, True, 8)
    assert pp["partial"] == mp["partial"] and pp["full"] == mp["full"]
    for k in pm:
        np.testing.assert_allclose(pm[k], mm[k], atol=1e-12)
