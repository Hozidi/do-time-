"""
Fake patient with a hidden timeline and a fallible hospital record (days).

    infection  ~ N(0, 1)                       hidden: when the patient was infected
    incubation = 3 + N(0, 0.7^2)               hidden delay
    onset      = infection + incubation        hidden: true symptom onset
    to_peak    = 4 + N(0, 1)                   hidden delay
    peak       = onset + to_peak               hidden: true inflammatory peak

    rec_exposure = infection + eA + rA         contact-tracing record   (eA ~ N(0, 1),     rA ~ N(0, 0.1^2))
    rec_onset    = onset + eB + rB             triage note of onset     (eB ~ N(0, 0.5^2), rB ~ N(0, 0.1^2))
    rec_peak     = peak + eC + rC              lab timestamp of peak    (eC ~ N(0, 0.3^2), rC ~ N(0, 0.1^2))
    monitor      = peak + N(0, 0.05^2)         bedside monitor, the sharp anchor ("the sun")

    dose_time    chosen by the doctor (the agent)
    response     = dose_time - onset + N(0, 1.5^2); reward -(response - y*)^2,
                   i.e. start the antiviral y* days after true onset, y* in {0.5, ..., 3}

Every e* is persistent per patient (a wrong record stays wrong); every r* is re-read each step.

Shifts (never announced to the agent):
    s0_normal
    s1_onset_clock_broken      triage system bug: rec_onset := 3 + N(0, 2^2) + rB, unrelated to the patient
    s2_onset_logged_2d_late    onset logged two days late:  rec_onset := onset + 2 + eB + rB
    s3_onset_logged_as_peak    the peak date entered as onset: rec_onset := peak + eB + rB
    s4_longer_incubation       a slower course (an intervention on a delay): incubation := 5 + N(0, 0.7^2)
    s5_god_shifts_time         same patient, infected two days later; every record moves with it

Tiers (the repo's convention): full (true times shown), partial (the hospital record, the default),
minimal (triage note only), partial_monitor (record plus bedside monitor). Linear-Gaussian with deterministic dwell, so pi*_O and the
gate are exact. Register it in presets.py (PRESETS["patient_time_v0"] = make_world) to use --world patient_time_v0.
"""
import math

import numpy as np

from .rollout import snap_idx
from .world import Exogenous, Linear, World


def make_world() -> World:
    ex = [Exogenous("U_tA", 1.0, math.inf), Exogenous("U_inc", 0.7, math.inf), Exogenous("U_pk", 1.0, math.inf),
          Exogenous("U_eA", 1.0, math.inf), Exogenous("U_eB", 0.5, math.inf), Exogenous("U_eC", 0.3, math.inf),
          Exogenous("U_rA", 0.1, 1), Exogenous("U_rB", 0.1, 1), Exogenous("U_rC", 0.1, 1),
          Exogenous("U_mon", 0.05, 1), Exogenous("U_bug", 2.0, math.inf), Exogenous("U_T", 1.5, 1)]
    mech = {"infection": Linear({}, {"U_tA": 1.0}),
            "incubation": Linear({}, {"U_inc": 1.0}, intercept=3.0),
            "onset": Linear({"infection": 1.0, "incubation": 1.0}),
            "to_peak": Linear({}, {"U_pk": 1.0}, intercept=4.0),
            "peak": Linear({"onset": 1.0, "to_peak": 1.0}),
            "rec_exposure": Linear({"infection": 1.0}, {"U_eA": 1.0, "U_rA": 1.0}),
            "rec_onset": Linear({"onset": 1.0}, {"U_eB": 1.0, "U_rB": 1.0}),
            "rec_peak": Linear({"peak": 1.0}, {"U_eC": 1.0, "U_rC": 1.0}),
            "monitor": Linear({"peak": 1.0}, {"U_mon": 1.0}),
            "response": Linear({"dose_time": 1.0, "onset": -1.0}, {"U_T": 1.0})}
    world = World(
        name="patient_time_v0",
        nodes=["infection", "incubation", "onset", "to_peak", "peak", "rec_exposure", "rec_onset", "rec_peak",
               "monitor", "dose_time", "response"],
        exogenous=ex, mechanisms=mech, action_nodes=["dose_time"], target="response",
        tiers={"full": ["infection", "incubation", "onset", "to_peak", "peak", "rec_exposure", "rec_onset",
                        "rec_peak", "monitor", "dose_time", "response"],          # god's view: true times shown
               "partial": ["rec_exposure", "rec_onset", "rec_peak", "dose_time", "response"],   # the hospital record
               "minimal": ["rec_onset", "dose_time", "response"],                            # triage note only
               "partial_monitor": ["rec_exposure", "rec_onset", "rec_peak", "monitor", "dose_time", "response"]},
        shifts={"s0_normal": {},
                "s1_onset_clock_broken": {"rec_onset": Linear({}, {"U_bug": 1.0, "U_rB": 1.0}, intercept=3.0)},
                "s2_onset_logged_2d_late": {"rec_onset": Linear({"onset": 1.0}, {"U_eB": 1.0, "U_rB": 1.0},
                                                                intercept=2.0)},
                "s3_onset_logged_as_peak": {"rec_onset": Linear({"peak": 1.0}, {"U_eB": 1.0, "U_rB": 1.0})},
                "s4_longer_incubation": {"incubation": Linear({}, {"U_inc": 1.0}, intercept=5.0)},
                "s5_god_shifts_time": {"infection": Linear({}, {"U_tA": 1.0}, intercept=2.0)}},
        action_grid=np.round(np.arange(-1.0, 11.5001, 0.5), 1),   # 26 points, the text interface's maximum
        steps=6,
        goals=np.round(np.arange(0.5, 3.0001, 0.5), 1),
        display={"infection": "i", "incubation": "n", "onset": "o", "to_peak": "q", "peak": "p",
                 "rec_exposure": "k1", "rec_onset": "k2", "rec_peak": "k3", "monitor": "m", "dose_time": "a",
                 "response": "y"},
        latent="onset",
        base_policy_label="normal-hospital Bayes (assumes records never fail)",
        description="Fake patient timeline with a fallible hospital record.",
    )
    world.reference_heuristics = {
        "trust the triage onset date": lambda r: snap_idx(world, r.obs[-1]["rec_onset"] + r.env.ystar)}
    return world
