"""The pre-registered recovery criterion for the mix_xl run (20 Dec 2026), fixed before training. See
paper/E_ward_recovery/PREREGISTRATION.md. All flip points are read on records the agent never trained or was validated on (TEST_SEED).

R1  Gate: in each of the 35 training domains (mix_eval.gate), the agent's dose error is less than 3 points above
    the true SCM's exact policy told the same interventions.
R2  Structure: the decoded network has one body source and no daylight-to-body edge, and the dose-point probes show
    no departing edge (told_recovery, trained sizes only).
R3  Parameters: every decoded parameter within its tolerance (a value on the tolerance counts as outside). The clock
    noise is the weight readout times the decoded light noise.
R4  Identification: for each of 13 networks wrong by the target resolution (PLANTED), the agent's flip points are
    closer to the true network than to the wrong one: mean per-record gain above zero, bootstrap 95% interval
    excluding zero. (The two clock-noise errors are judged in R3: flip points do not see the clock noise.)
R5  Calibration: in each mixture domain where the true network's flip point lies inside the readable range on at
    least 30 records, the agent's logit flip points regress on the true ones with a slope in [0.8, 1.25], and the
    median exact gap |q*_agent - q*_true| is at most 0.05.
The CBN counts as recovered only if R1 to R5 all pass. The generalisation test runs only then.

Exact gap (the change from mix_recovery.score, fixed before this run): a flip point outside the readable range
(1e-3 to 1 - 1e-3) is no longer scored as a gap of 1. The true network's flip point is used unclipped; an agent that
does not flip in the range is placed at the nearer edge, which gives a lower bound on its gap.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from . import mix_recovery as MR

TEST_SEED, VALIDATION_SEED = 7777, 9001
LO, HI = 1e-3, 1 - 1e-3
PLANTED = {"light noise x1.25": {"light noise (x)": 1.25}, "light noise x0.8": {"light noise (x)": 0.8},
           "cortisol 0.25 h late": {"cortisol phase (h)": 0.25}, "temperature 0.25 h late": {"temperature phase (h)": 0.25},
           "body as two sources": {"body sources": 2}, "prior weight 0.4 near doses": {"prior: uniform weight": 0.6},
           "prior weight 0.6 near doses": {"prior: uniform weight": 0.4},
           "daylight 0.25 h late": {"daylight phase (h)": 0.25}, "day 1 h longer": {"daylight half-length (h)": 13.0},
           "chronotype spread x1.5": {"chronotype spread (x)": 1.5},
           "chronotype spread x0.67": {"chronotype spread (x)": 0.67},
           "body noise x1.5": {"body noise (x)": 1.5}, "daylight moves the body": {"daylight moves the body": True}}
GRIDS = dict(MR.GRIDS, **{"prior: uniform weight": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]})
MIN_FLIPS, SLOPE_RANGE, GAP_MAX = 30, (0.8, 1.25), 0.05


def q_true_unclipped(x, sig, net) -> np.ndarray:
    """A network's exact flip point on each record (nan if its decision never depends on q)."""
    (Z1, M1), (Z0, M0) = MR._evidence(x, sig, net)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = Z0 - Z1 + np.log((0.5 - M0) / (M1 - 0.5))
    return np.where((M1 - 0.5) * (M0 - 0.5) < 0, 1.0 / (1.0 + np.exp(-lo)), np.nan)


def exact_gap(qa: np.ndarray, qt: np.ndarray) -> np.ndarray:
    """Per record, over records where the agent flips in range or the network's flip lies in range."""
    a = ~np.isnan(qa)
    t_in = ~np.isnan(qt) & (qt > LO) & (qt < HI)
    use = a | t_in
    d = np.where(a & ~np.isnan(qt), np.abs(qa - qt),
                 np.where(a, np.minimum(qa, 1 - qa), np.minimum(qt, 1 - qt)))
    return d[use]


def _agent_dist(qa, qn):
    """Per record where the agent flips: distance to a network's flip point (lower bound where the network never
    flips). Used for R4."""
    m = ~np.isnan(qa)
    return np.where(np.isnan(qn), np.minimum(qa, 1 - qa), np.abs(qa - qn))[m]


def records(seed: int = TEST_SEED, n: int = 1000):
    return {name: MR.domain_records(name, n, seed) for name, _, _ in MR.MIX_DOMAINS}


def true_flip_points(recs) -> Dict[str, np.ndarray]:
    net = MR.network()
    return {d: q_true_unclipped(*recs[d], net) for d in recs}


def planted_flip_points(recs) -> Dict[str, Dict[str, np.ndarray]]:
    return {name: {d: q_true_unclipped(*recs[d], MR.network(**th)) for d in recs} for name, th in PLANTED.items()}


# Amendment 4 (20 Dec, before the TimeAgent 14B verdict was opened): R5's slope is read the standard way round,
# the true flip logit regressed on the agent's (1/b, so 1 still means calibrated). The registered direction (agent on
# truth) gives Var(agent)/Var(truth) < 1 for any calibrated predictor that makes errors at all; it is still reported.
R5_DIRECTION = "reverse"                                         # "registered" scores R5 as first pre-registered


def calibration(readout, qtrue, direction: str = None) -> Dict:
    direction = direction or R5_DIRECTION
    out = {}
    for d, qt in qtrue.items():
        if MR.R5_DOMAINS is not None and d not in MR.R5_DOMAINS:
            continue                                            # v3: only where the stated chance matters
        qa = readout[d]
        t_in = ~np.isnan(qt) & (qt > LO) & (qt < HI)
        if t_in.sum() < MIN_FLIPS:
            continue
        both = t_in & ~np.isnan(qa)
        la, lt = np.log(qa[both] / (1 - qa[both])), np.log(qt[both] / (1 - qt[both]))
        enough = both.sum() >= 10
        s_reg = float(np.polyfit(lt, la, 1)[0]) if enough else float("nan")
        s_rev = float(1.0 / np.polyfit(la, lt, 1)[0]) if enough else float("nan")
        slope = s_rev if direction == "reverse" else s_reg
        gap = float(np.median(exact_gap(qa, qt)))
        ok = SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1] and gap <= GAP_MAX
        out[d] = {"slope": round(slope, 3), "slope (registered: agent on truth)": round(s_reg, 3),
                  "slope (amendment 4: truth on agent)": round(s_rev, 3), "direction": direction,
                  "median exact gap": round(gap, 4), "true flips in range": int(t_in.sum()), "passes": bool(ok)}
    return out


def planted_test(readout, qtrue, qplanted, boot: int = 2000, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, qp in qplanted.items():
        gain = np.concatenate([_agent_dist(readout[d], qp[d]) - _agent_dist(readout[d], qtrue[d]) for d in qtrue])
        if len(gain) == 0:
            out[name] = {"mean gain": None, "95% interval": None, "passes": False}
            continue
        bs = [np.mean(rng.choice(gain, len(gain))) for _ in range(boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[name] = {"mean gain": round(float(gain.mean()), 5), "95% interval": [round(float(lo), 5), round(float(hi), 5)],
                     "passes": bool(lo > 0)}
    return out


# Clock noise is read continuously (weights readout x decoded light noise), not off a grid, and flip points do not see
# it, so R3 is its only check. Its tolerance sits halfway (geometrically) between the SCM and the planted errors
# (x0.8, x1.25), as the light-noise grid's accepted values (x0.9 to x1.1) do. Found by the dry run on 20 Dec, before
# any verdict: with the x1.25 band, an exact reader with clock noise x1.25 read 0.186 h and counted as recovered.
CLOCK_NOISE_RATIO = 1.25 ** 0.5


def score_v2(dec: Dict, ew: Dict, readout, qtrue, qplanted, gate: Dict = None) -> Dict:
    base = MR.score(dec, ew)                                    # R2 edges and R3 tolerances, as before
    params = base["parameters"]
    cn = params["clock noise (h)"]
    r = cn["recovered"] / cn["SCM"]
    cn["within tolerance"] = bool(1.0 / CLOCK_NOISE_RATIO + 1e-9 < r < CLOCK_NOISE_RATIO - 1e-9)
    r2 = params["body sources"]["within tolerance"] and params["daylight moves the body"]["within tolerance"] \
        and base["no departing edges"]
    r3 = all(v["within tolerance"] for k, v in params.items() if k not in ("body sources", "daylight moves the body"))
    r4 = planted_test(readout, qtrue, qplanted)
    r5 = calibration(readout, qtrue)
    res = {"R1 gate": None if gate is None else gate["passed (every gap under 3 points)"],
           "R2 structure": bool(r2), "R3 parameters": bool(r3),
           "R4 closer to the truth than every planted error": all(v["passes"] for v in r4.values()),
           "R5 calibration": all(v["passes"] for v in r5.values()) and len(r5) > 0,
           "parameters": params, "planted": r4, "calibration by domain": r5,
           "departing edges": ew["departing edges"]}
    res["CBN recovered"] = bool(all(res[k] for k in ("R2 structure", "R3 parameters",
                                                     "R4 closer to the truth than every planted error",
                                                     "R5 calibration")) and (gate is None or res["R1 gate"]))
    return res
