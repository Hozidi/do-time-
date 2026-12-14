"""Checks for the WardPFN (causal_worlds/time_of_day_pfn.py) on a few CPU steps."""
import numpy as np

from causal_worlds import time_of_day_pfn as P
from causal_worlds import time_of_day_world as w


def test_ward_pfn_trains_resumes_and_tests():
    try:
        w.set_world(2)
        X, T = P.draw_wards(3, 5, True, np.random.default_rng(0))
        assert X.shape == (3, 5, P.n_features()) and T.shape == (3, 5)
        saved = []
        opts = dict(seed=0, lr=1e-3, steps=3, k=5, wards=4, log_every=1, warmup=1, ckpt_minutes=0.0,
                    d=16, layers=1, heads=2, ff=32)
        m, st = P.train_pfn(True, opts, "cpu", lambda s: None, checkpoint=saved.append)
        assert st["step"] == 3 and saved
        m2, st2 = P.train_pfn(True, dict(opts, steps=4), "cpu", lambda s: None, state=st)
        assert st2["step"] == 4
        r = P.evaluate_pfn(m2, 5, "cpu", n=10, seed=0)
        assert set(r) == {g.name for g in w.TEST_REGIMES} and "majority vote" in r["normal"]
        pr = P.probe_pfn(m2, 5, "cpu", n=10)
        assert "all four clocks (the server)" in pr
    finally:
        w.set_world(1)


def test_learners_start_from_any_model_keep_a_gate_history_and_answer_every_task():
    try:
        w.set_world(2)
        o = dict(seed=0, lr=1e-3, steps=2, k=5, wards=4, log_every=1, warmup=1, d=16, layers=1, heads=2, ff=32)
        mt, _ = P.train_pfn(True, o, "cpu", lambda s: None)
        gate = P.gate_records(k=5, n_per_kind=10)
        assert set(gate) == {k for k, _ in w.TRAIN_FAMILY} and gate["no break"]["X"].shape[:2] == (2, 5)
        passed, rows = P.gate_check(mt, "night shift (22:00 to 06:00)", gate, "cpu")
        assert isinstance(passed, bool) and all(len(v) == 2 for v in rows.values())
        hist = lambda m: dict(zip(("gate", "kinds"), P.gate_check(m, "meals 07:30, 12:30, 18:30 (1 h)", gate, "cpu")))
        lo = dict(o, objective="dose", task="meals 07:30, 12:30, 18:30 (1 h)", steps=3, eval_steps=[1, 3])
        ml, sl = P.train_pfn(True, lo, "cpu", lambda s: None, init=mt.state_dict(), history=hist)
        assert [h["step"] for h in sl["history"]] == [0, 1, 3] and sl["history"][1]["outcomes"] == 20
        ml2, sl2 = P.train_pfn(True, dict(lo, steps=4), "cpu", lambda s: None, state=sl, history=hist)
        assert [h["step"] for h in sl2["history"]] == [0, 1, 3] and sl2["step"] == 4
        r = P.evaluate_decisions(mt, {"from the time encoder": {"meals 07:30, 12:30, 18:30 (1 h)": ml2}}, 5, "cpu",
                                 n=10, seed=0)
        row = r["server +3 h (four clocks wrong)"]
        assert set(row) == set(P.TASKS) and "from the time encoder" in row["meals 07:30, 12:30, 18:30 (1 h)"]
        assert "from the time encoder" not in row[P.TRAINED] and "majority vote" in row[P.TRAINED]
        assert P.TASKS["night shift (22:00 to 06:00)"](np.array([23.0, 3.0, 12.0])).tolist() == [True, True, False]
    finally:
        w.set_world(1)


def test_a_warm_start_keeps_the_encoder_and_a_new_head():
    try:
        w.set_world(2)
        import torch
        o = dict(seed=0, lr=0.0, steps=1, k=5, wards=4, log_every=1, warmup=1, d=16, layers=1, heads=2, ff=32)
        mt, _ = P.train_pfn(True, o, "cpu", lambda s: None)
        ml, _ = P.train_pfn(True, dict(o, objective="dose", seed=1), "cpu", lambda s: None, init=mt.state_dict())
        assert torch.allclose(ml.enc[0].weight, mt.enc[0].weight) and ml.head[-1].out_features == 1
        assert P.reads_time(mt) and not P.reads_time(ml)
    finally:
        w.set_world(1)


def test_lp_ft_freezes_the_body_first_and_probes_read_any_decision():
    try:
        w.set_world(2)
        import torch
        o = dict(seed=0, lr=1e-2, steps=2, k=5, wards=4, log_every=1, warmup=1, d=16, layers=1, heads=2, ff=32)
        mt, _ = P.train_pfn(True, o, "cpu", lambda s: None)
        lo = dict(o, objective="dose", task="night shift (22:00 to 06:00)", head_only_steps=2, body_lr_scale=0.1)
        ml, st = P.train_pfn(True, lo, "cpu", lambda s: None, init=mt.state_dict())
        assert torch.allclose(ml.enc[0].weight, mt.enc[0].weight)          # body frozen for the first 2 steps
        ml2, _ = P.train_pfn(True, dict(lo, steps=3), "cpu", lambda s: None, state=st)
        assert not torch.allclose(ml2.enc[0].weight, mt.enc[0].weight)     # then it learns
        pr = P.probe_task(P.task_decider(ml2, "night shift (22:00 to 06:00)", 5, "cpu"), "night shift (22:00 to 06:00)",
                          n=10)
        assert set(pr) >= {"all four clocks (the server)", "sensor 1 (window light)"}
        # on the trained schedule the general probe agrees with the original one
        a = P.probe_task(P.task_decider(mt, P.TRAINED, 5, "cpu"), P.TRAINED, n=10)
        b = P.probe_pfn(mt, 5, "cpu", n=10)
        assert all((np.isnan(a[k]) and np.isnan(b[k])) or abs(a[k] - b[k]) < 1e-9 for k in a)
    finally:
        w.set_world(1)
