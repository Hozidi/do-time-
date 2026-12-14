"""Checks for the mixed-cue world (causal_worlds/time_cues.py)."""
import numpy as np
import torch

from causal_worlds.time_cues import (CueTimePFN, FORMATS, _sample_full, cue_cfg, cue_encoder_onset,
                                     oracle_cue_onset, sample_cue_hospital, sample_cues)
from causal_worlds.time_transfer import SHIFTS, oracle_onset, sample_hospital, sample_toy


def test_full_sampler_matches_hospital():
    for s in SHIFTS:
        Y1, on1 = sample_hospital(500, s, np.random.default_rng(3))
        Y2, on2, peak = _sample_full(500, s, np.random.default_rng(3))
        assert np.allclose(Y1, Y2) and np.allclose(on1, on2) and np.all(peak > on2 - 5)


def test_oracle_reduces_to_clock_oracle():
    rng = np.random.default_rng(0)
    for s in SHIFTS:
        Y, R, on = sample_cue_hospital(1000, "clocks", s, rng)
        assert np.allclose(oracle_cue_onset(Y, R, "clocks", s), oracle_onset(Y, s))


def test_report_helps_the_bayes_doctor():
    rng = np.random.default_rng(1)
    mse = {}
    for fmt in FORMATS:
        Y, R, on = sample_cue_hospital(20000, fmt, "s0_normal", rng)
        mse[fmt] = np.mean((oracle_cue_onset(Y, R, fmt, "s0_normal") - on) ** 2)
    assert mse["clocks + report"] < mse["clocks"] < mse["no triage clock"]
    assert mse["no triage clock + report"] < mse["no triage clock"]


def test_toy_world_unchanged_and_cue_model_runs():
    cfg = cue_cfg(K=8, d_model=32, n_layers=1, n_heads=2, ff=64, batch=4)
    g = torch.Generator().manual_seed(0)
    b0 = sample_toy(4, 4, cfg, g, "cpu", 0.5)
    assert torch.allclose(b0["t"][:, :4], b0["t_all"][:, -1])
    for gaps in (True, False):
        g = torch.Generator().manual_seed(1)
        b = sample_cues(4, 4, cfg, g, "cpu", 0.5, gaps)
        assert b["pu"][..., 0].sum() == 0 and b["y"].shape == b["u"].shape == b["pc"].shape
        if not gaps:
            assert b["pc"][..., :4].min() == 1
        nll, _ = CueTimePFN(cfg).heads(b)
        assert all(torch.isfinite(v).all() for v in nll.values())
    m = CueTimePFN(cfg).eval()
    Y, R, _ = sample_cue_hospital(6, "no triage clock + report", "s0_normal", np.random.default_rng(2))
    Yc = np.stack([sample_cue_hospital(6, "no triage clock + report", "s0_normal", np.random.default_rng(i))[0]
                   for i in range(8)], 1)
    Rc = np.stack([sample_cue_hospital(6, "no triage clock + report", "s0_normal", np.random.default_rng(i))[1]
                   for i in range(8)], 1)
    est = cue_encoder_onset(m, Y, R, Yc, Rc)
    assert est.shape == (6,) and np.isfinite(est).all()
