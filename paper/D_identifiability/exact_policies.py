"""Dry run of the recovery protocol (causal_worlds/mix_recovery.py) on perfect agents: exact readers of known
networks, read only through their decisions, exactly as a frozen agent is. The true SCM's reader must be scored
"CBN recovered"; each wrong reader must come back with its own wrong values and be scored not recovered.

    python paper/D_identifiability/exact_policies.py [agents, comma-separated, or all] [tag]
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from causal_worlds.ward_recovery import mix_recovery as MR                    # noqa: E402
from causal_worlds.ward_recovery import told_family as TF                     # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402

AGENTS = {"true SCM": {},
          "light noise x1.25": {"light noise (x)": 1.25},
          "clock noise x0.8": {"clock noise (h)": 0.12},
          "cortisol 0.25 h late": {"cortisol phase (h)": 0.25},
          "body as two sources": {"body sources": 2},
          "prior weight 0.4 near doses": {"prior: uniform weight": 0.6},
          "daylight 0.25 h late": {"daylight phase (h)": 0.25},
          "chronotype spread x1.5": {"chronotype spread (x)": 1.5},
          "daylight moves the body": {"daylight moves the body": True}}


def reader_for_dose_points(net):
    """The reader as the dose-point protocol calls it: records carry what it is told."""
    attrs, told = net
    win = w.in_window(w.GRID).astype(float)

    def decide(x):
        with MR.believing(attrs):
            s = told(x["sigma"]) if told else x["sigma"]
            return (TF.told_posterior(x, s, 25) @ win) > 0.5
    return decide


if __name__ == "__main__":
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    names = list(AGENTS) if len(sys.argv) < 2 or sys.argv[1] == "all" else sys.argv[1].split(",")
    tag = sys.argv[2] if len(sys.argv) > 2 else "all"
    root = pathlib.Path(__file__).resolve().parents[2]
    out = {}
    for name in names:
        t0 = time.time()
        net = MR.network(**AGENTS[name])
        readout = MR.flip_readout(lambda x, sig: MR.reader_decide_q(x, sig, net))
        dec = MR.decode(readout, log=lambda m: print(m, flush=True))
        memo = root / ".cache" / "mix_dry" / f"{name.replace(' ', '_')}.json"
        memo.parent.mkdir(parents=True, exist_ok=True)
        ew = MR.edges_and_weights(reader_for_dose_points(net), memo=str(memo))
        sc = MR.score(dec, ew)
        out[name] = {"planted": AGENTS[name], "decoded": dec, "edges and weights": ew, "score": sc}
        MR.save(str(pathlib.Path(__file__).with_name(f"exact_policies_{tag}.json")), out)
        wrong = {p: r["recovered"] for p, r in sc["parameters"].items() if not r["within tolerance"]}
        print(f"=== {name}: CBN recovered {sc['CBN recovered']}; outside tolerance {wrong}; departing edges "
              f"{ew['departing edges']}; worst fit {max(v['median |dq*|'] for v in dec['fit'].values()):.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
