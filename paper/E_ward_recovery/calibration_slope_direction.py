"""Amendment 4's checks: is the H100 WardPFN miscalibrated, or does R5's registered slope direction penalise any
calibrated predictor that makes errors?

1. The agent's dose probability against the exact told posterior, record by record, at q = 0.25, 0.5, 0.75 (test
   seed 7785): slope of logit p_agent on logit p_exact, scatter and mean bias, in every R5 domain.
2. R5 both ways round (registered: agent on truth; amended: truth on agent) on test seeds 7785-7788 for the H100
   agent, the CPU fine-tune, the exact reader and the readers tempered by 0.9 and 0.8.
3. The planted wrong networks on seed 7785, both directions: whatever failed before must still fail.

Usage: python paper/E_ward_recovery/calibration_slope_direction.py PATH_H100_STATE PATH_CPU_FT_STATE  -> calibration_slope_direction.json
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from causal_worlds import time_of_day_world as w, time_of_day_pfn as P  # noqa: E402
from causal_worlds.ward_recovery import mix_criteria as C, mix_recovery as MR, told_family as TF  # noqa: E402
import score_agent as V  # noqa: E402

NET = MR.network()


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def reader_decide_q(x, sig, s=1.0):
    """The told reader with the record's evidence of the break tempered by s (s = 1: exact)."""
    (Z1, M1), (Z0, M0) = MR._evidence(x, sig, NET)
    m = np.maximum(Z1, Z0)
    e1, e0 = np.exp(s * (Z1 - m)), np.exp(s * (Z0 - m))
    return lambda q: (q * e1 * M1 + (1 - q) * e0 * M0) / (q * e1 + (1 - q) * e0) > 0.5


def both_ways(qa, qt):
    t_in = ~np.isnan(qt) & (qt > C.LO) & (qt < C.HI)
    m = t_in & ~np.isnan(qa)
    la, lt = lg(qa[m]), lg(qt[m])
    reg, rev = float(np.polyfit(lt, la, 1)[0]), float(1 / np.polyfit(la, lt, 1)[0])
    gap = float(np.median(C.exact_gap(qa, qt)))
    ok = lambda s: bool(C.SLOPE_RANGE[0] <= s <= C.SLOPE_RANGE[1] and gap <= C.GAP_MAX)
    return {"registered slope": round(reg, 3), "reversed slope": round(rev, 3), "median gap": round(gap, 4),
            "passes registered": ok(reg), "passes reversed": ok(rev)}


def main(h100_state, cpu_state):
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    P.RICH, P.DOMAIN_DIM = True, TF.DIM
    torch.set_num_threads(2)
    models = {"H100 agent": V.load(h100_state), "CPU fine-tune": V.load(cpu_state)}
    decide = {k: P.decide_records(m, 1, "cpu") for k, m in models.items()}
    out = {"dose probability vs exact (seed 7785)": {}, "R5 both ways": {}, "planted networks (seed 7785)": {}}

    recs = C.records(7785)
    for d in MR.R5_DOMAINS:
        x, sig = recs[d]
        col = 5 * TF.VALUE_NODES.index(sig[-1][0]) + 1
        (Z1, M1), (Z0, M0) = MR._evidence(x, sig, NET)
        m = np.maximum(Z1, Z0)
        e1, e0 = np.exp(Z1 - m), np.exp(Z0 - m)
        row = {}
        for q in (0.25, 0.5, 0.75):
            dom = np.tile(TF.encode(sig), (len(x["T"]), 1))
            dom[:, col] = q
            pa = P.p_dose(models["H100 agent"], P.features(dict(x, domain=dom))[:, None], "cpu").reshape(-1)
            pe = (q * e1 * M1 + (1 - q) * e0 * M0) / (q * e1 + (1 - q) * e0)
            a, b = lg(pa), lg(pe)
            mid = np.abs(b) < 3
            fit = np.polyfit(b[mid], a[mid], 1)
            row[str(q)] = {"slope": round(float(fit[0]), 3),
                           "scatter (logit SD)": round(float(np.std(a[mid] - np.polyval(fit, b[mid]))), 3),
                           "mean bias (logit)": round(float(np.mean(a[mid] - b[mid])), 3), "records": int(mid.sum())}
        out["dose probability vs exact (seed 7785)"][d] = row
        print(d, {q: (r["slope"], r["mean bias (logit)"]) for q, r in row.items()}, flush=True)

    for seed in (7785, 7786, 7787, 7788):
        recs = C.records(seed)
        qt = C.true_flip_points(recs)
        for name in list(decide) + ["exact reader", "tempered x0.9", "tempered x0.8"]:
            t0 = time.time()
            if name in decide:
                ro = {d: MR.bisect_q(MR.agent_decide_q(decide[name], *recs[d]), len(recs[d][0]["T"])) for d in MR.R5_DOMAINS}
            else:
                s = {"exact reader": 1.0, "tempered x0.9": 0.9, "tempered x0.8": 0.8}[name]
                ro = {d: MR.bisect_q(reader_decide_q(*recs[d], s), len(recs[d][0]["T"])) for d in MR.R5_DOMAINS}
            res = {d: both_ways(ro[d], qt[d]) for d in MR.R5_DOMAINS}
            out["R5 both ways"][f"{seed} {name}"] = res
            print(seed, name, f"({time.time() - t0:.0f} s): registered fails",
                  sum(not v["passes registered"] for v in res.values()), "reversed fails",
                  sum(not v["passes reversed"] for v in res.values()), flush=True)

    recs = C.records(7785)
    qt, qp = C.true_flip_points(recs), C.planted_flip_points(recs)
    for name in C.PLANTED:
        res = {d: both_ways(qp[name][d], qt[d]) for d in MR.R5_DOMAINS}
        out["planted networks (seed 7785)"][name] = {
            "fails registered": [d for d, v in res.items() if not v["passes registered"]],
            "fails reversed": [d for d, v in res.items() if not v["passes reversed"]], "by domain": res}
    json.dump(out, open(pathlib.Path(__file__).with_suffix(".json"), "w"), indent=1)
    print("wrote calibration_slope_direction.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
