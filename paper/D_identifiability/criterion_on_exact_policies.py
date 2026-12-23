"""Dry run of the pre-registered criterion (causal_worlds/ward_recovery/mix_criteria.py, R2 to R5) on perfect agents: the true SCM's
exact policy must pass; every policy of a network wrong by the target resolution must fail. Flip points are read by
bisection on the reader's own decisions, on the test records, exactly as for a frozen agent.

    python paper/D_identifiability/criterion_on_exact_policies.py <agents, comma-separated, or all> <tag> [edges]
Edges and weights (slow) only with the third argument; without it R2's edge part and R3's clock noise are taken from
the SCM's own values, which is stated in the output.
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from causal_worlds.ward_recovery import mix_criteria as C                     # noqa: E402
from causal_worlds.ward_recovery import mix_recovery as MR                    # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402
import exact_policies as DR1                              # noqa: E402

AGENTS = dict({"true SCM": {}}, **C.PLANTED, **{"clock noise x0.8": {"clock noise (h)": 0.12},
                                               "clock noise x1.25": {"clock noise (h)": 0.1875}})
# Near-optimal agents (20 Dec): the true network, with the record's evidence tempered (log likelihood ratio and log
# evidence times s), as a slightly under-confident learner would be. The criterion should pass s = 0.9.
TEMPERED = {"true SCM evidence x0.9": 0.9, "true SCM evidence x0.8": 0.8}
AGENTS.update({k: {} for k in TEMPERED})


def tempered_decide_q(x, sig, net, s):
    (Z1, M1), (Z0, M0) = MR._evidence(x, sig, net)
    m = np.maximum(Z1, Z0)
    e1, e0 = np.exp(s * (Z1 - m)), np.exp(s * (Z0 - m))
    return lambda q: (q * e1 * M1 + (1 - q) * e0 * M0) / (q * e1 + (1 - q) * e0) > 0.5

if __name__ == "__main__":
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    names = list(AGENTS) if sys.argv[1] == "all" else sys.argv[1].split(",")
    tag, edges = sys.argv[2], len(sys.argv) > 3
    root = pathlib.Path(__file__).resolve().parents[2]
    recs = C.records(C.TEST_SEED)
    qtrue = C.true_flip_points(recs)
    qplanted = C.planted_flip_points(recs)
    out = {}
    for name in names:
        t0 = time.time()
        net = MR.network(**AGENTS[name])
        dq = (lambda x, sig: tempered_decide_q(x, sig, net, TEMPERED[name])) if name in TEMPERED else \
            (lambda x, sig: MR.reader_decide_q(x, sig, net))
        readout = {d: MR.bisect_q(dq(*recs[d]), len(recs[d][0]["T"])) for d in recs}
        dec = MR.decode(readout, seed=C.TEST_SEED, log=lambda m: None, grids=C.GRIDS)
        if edges:
            memo = root / ".cache" / "mix_dry_v2" / f"{name.replace(' ', '_')}.json"
            memo.parent.mkdir(parents=True, exist_ok=True)
            ew = MR.edges_and_weights(DR1.reader_for_dose_points(net), memo=str(memo))
        else:
            cn = AGENTS[name].get("clock noise (h)", 0.15)
            ew = {"departing edges": [], "clock noise read (h)": {"morning": cn, "afternoon": cn}, "edges into T": None,
                  "note": "edges and weights not run: SCM values assumed"}
        sc = C.score_v2(dec, ew, readout, qtrue, qplanted)
        out[name] = {"planted": AGENTS[name], "decoded": dec, "edges and weights": ew, "score": sc}
        MR.save(str(pathlib.Path(__file__).with_name(f"criterion_{tag}.json")), out)
        failed = [k for k in ("R2 structure", "R3 parameters", "R4 closer to the truth than every planted error",
                              "R5 calibration") if not sc[k]]
        print(f"=== {name}: CBN recovered {sc['CBN recovered']}; fails {failed} ({time.time() - t0:.0f} s) [domains "
              f"{MR.DOMAINS_VERSION}] R4 failing {[k for k, v in sc['planted'].items() if not v['passes']]} "
              f"R5 {[(k.split(': ')[1], v['slope']) for k, v in sc['calibration by domain'].items()]} "
              f"theta {[(k, v) for k, v in dec['theta'].items() if v != MR.TRUTH.get(k)]}", flush=True)
