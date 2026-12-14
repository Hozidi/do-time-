"""Small checks of the kidney world: each one states a fact the report relies on."""
import numpy as np

from causal_worlds import kidney_time as KT
from causal_worlds import kidney_world as KW


def test_stage_boundaries_follow_kdigo():
    # G1 >= 90, G2 60-89, G3a 45-59, G3b 30-44, G4 15-29, G5 < 15 (index 0 = G1 ... 5 = G5)
    gfr = [95, 90, 89.9, 60, 59.9, 45, 30, 15, 14.9]
    assert KW.stage(gfr).tolist() == [0, 0, 1, 1, 2, 2, 3, 4, 5]


def test_cystatin_inverse_undoes_the_equation():
    gfr = np.array([10.0, 30.0, 60.0, 90.0, 120.0])
    for female in (False, True):
        back = KW.egfr_cys(KW.scys_typical(gfr, 50.0, female), 50.0, female)
        assert np.allclose(back, gfr)


def test_each_break_moves_its_own_clock_by_its_own_amount():
    cov = dict(weight=70.0, height=170.0, age=50.0, female=False)
    # trimethoprim (f) acts on creatinine only: same kidney (GFR 60), creatinine up by the lost secretion, 1 + s
    blocked = KW.mean_log_cr(60.0, cov, s=0.15, f=1.0, g=1.0)
    free = KW.mean_log_cr(60.0, cov, s=0.15, f=0.0, g=1.0)
    assert np.isclose(np.exp(blocked - free), 1.15)
    # steroids (c) act on cystatin C only: up by a factor 1 + c (and mean_log_cr has no c to receive it)
    assert np.isclose(np.exp(KW.mean_log_cys(60.0, cov, c=0.3) - KW.mean_log_cys(60.0, cov, c=0.0)), 1.3)


def test_progression_needs_a_25_percent_fall_and_a_worse_stage():
    t = np.array([[0.0, 100.0, 200.0]] * 2)
    g = np.array([[60.0, 60.0, 40.0],     # fall of a third and G2 -> G3b: progression at the last visit
                  [60.0, 58.0, 57.0]])    # worse stage (G3a) but a fall of only 5 %: no progression
    flags = KT.progression_flags(g, t)
    assert flags.tolist() == [[False, False, True], [False, False, False]]


def test_calibration_hits_the_published_ckd_epi_accuracy():
    p = KW.calibrate(np.random.default_rng(0), n=8000)
    x = KW.sample(20000, "normal", np.random.default_rng(5), p)
    sc = KW.equation_scores(x)
    assert abs(sc["CKD-EPI creatinine"]["p30"] - 87.0) < 1.5           # Inker et al. 2021: about 87 %
    assert abs(sc["CKD-EPI creatinine + cystatin C"]["p30"] - 90.7) < 1.5
    assert abs(sc["CKD-EPI creatinine"]["bias"]) < 3.0                 # K makes it nearly unbiased
