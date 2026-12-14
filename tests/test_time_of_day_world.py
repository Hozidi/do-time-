"""Checks for the time-of-day world (causal_worlds/time_of_day_world.py)."""
import numpy as np

from causal_worlds import time_of_day_world as w


def test_windows_and_sampling():
    assert w.in_window(np.array([8.5, 7.0, 21.7, 17.0])).tolist() == [True, False, True, True]
    x = w.sample(50, w.TEST_REGIMES[0], np.random.default_rng(0))
    assert x["clocks"].shape == (50, w.R, 4) and x["light"].shape == (50, w.R)
    assert np.all((x["clocks"] >= 0) & (x["clocks"] < 24))


def test_server_break_moves_four_clocks_together():
    reg = next(r for r in w.TEST_REGIMES if r.name.startswith("server +3"))
    x = w.sample(200, reg, np.random.default_rng(1))
    err = w.circ(x["clocks"][:, -1, :] - x["T"][:, None])
    assert np.allclose(np.median(err, 0), 3.0, atol=0.1)


def test_aware_doctor_is_good_and_vote_fails_when_the_server_breaks():
    rng = np.random.default_rng(2)
    x = w.sample(400, w.TEST_REGIMES[0], rng)
    assert np.mean(w.bayes_aware(x, w.TEST_REGIMES[0]) != w.in_window(x["T"])) < 0.06
    reg = next(r for r in w.TEST_REGIMES if r.name.startswith("server +3"))
    x = w.sample(400, reg, rng)
    truth = w.in_window(x["T"])
    assert np.mean(w.majority_vote(x) != truth) > 0.25
    assert np.mean(w.bayes_mixture(x, True) != truth) < 0.2


def test_balanced_training_draws_and_matched_doctor():
    rng = np.random.default_rng(3)
    x = w.sample_training(40, True, rng, balanced=True)
    assert w.in_window(x["T"]).sum() == 20                     # exactly half inside a dose window
    assert 0.3 < w.P_IN < 0.4
    x = w.sample(400, w.TEST_REGIMES[0], rng)
    nat, bal = w.bayes_mixture(x, True), w.bayes_mixture(x, True, balanced=True)
    assert bal.sum() >= nat.sum()                              # the balanced doctor doses a little more readily
    assert np.mean(bal != w.in_window(x["T"])) < 0.08          # and is still good in the normal ward


def test_server_share_changes_only_how_often_the_server_breaks():
    rng = np.random.default_rng(4)
    kinds = [w.draw_training_regime(rng, True, 0.5).name for _ in range(4000)]
    assert abs(kinds.count("server shifted") / 4000 - 0.5) < 0.03
    assert set(kinds) == {k for k, _ in w.TRAIN_FAMILY}


def test_world_two_gives_every_intervention_a_mark():
    try:
        w.set_world(2)
        assert w.R == 7 and w.LAG.tolist() == [12, 9, 6, 3, 2, 1, 0]
        assert set(np.abs(w.SHIFTS)) == {1, 2, 3, 4, 5, 6}                     # whole hours
        r = w.regime_of_kind(np.random.default_rng(0), "server shifted")
        assert float(r.server_shift).is_integer()
        x = w.sample(300, r, np.random.default_rng(1))
        truth = w.in_window(x["T"])
        assert np.mean(w.bayes_mixture(x, True, jet_lag=True) != truth) < 0.06     # the best single policy copes
        assert np.mean(w.majority_vote(x) != truth) > 0.2                          # the cue vote still does not
    finally:
        w.set_world(1)
    assert w.R == 4 and w.LAG.tolist() == [3, 2, 1, 0]
