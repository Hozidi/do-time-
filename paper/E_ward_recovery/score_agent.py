"""The pre-registered verdict for mix_xl seeds (PREREGISTRATION.md), on records no seed trained or was validated on.
Order: R1 gate, then R2 to R5 (the CBN recovery). The generalisation test runs only for a seed whose CBN is recovered.

    python paper/E_ward_recovery/score_agent.py <run folder> [seed folders, comma-separated]
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_worlds.ward_recovery import mix_criteria as C                     # noqa: E402
from causal_worlds.ward_recovery import mix_eval as E                         # noqa: E402
from causal_worlds.ward_recovery import mix_recovery as MR                    # noqa: E402
from causal_worlds.ward_recovery import told_family as TF                     # noqa: E402
from causal_worlds import time_of_day_pfn as P                  # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402


def load(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    sd = ck["model"]
    d = sd["enc.0.weight"].shape[0]
    layers = len({k.split(".")[2] for k in sd if k.startswith("backbone.layers.")})
    ff = sd["backbone.layers.0.linear1.weight"].shape[0]
    m = P.build_model(d, layers, ck.get("opts", {}).get("heads", 8 if d >= 256 else 4), ff)
    m.load_state_dict(sd)
    m.eval()
    return m


if __name__ == "__main__":
    run = pathlib.Path(sys.argv[1])
    seeds = sys.argv[2].split(",") if len(sys.argv) > 2 else sorted(p.name for p in run.iterdir() if p.name.startswith("mix_xl"))
    torch.set_num_threads(int(__import__('os').environ.get('THREADS', '1')))   # results do not depend on it
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    if __import__("os").environ.get("GRID_MIDPOINTS") == "1":      # Amendment 9: slots evaluated at their midpoints
        from causal_worlds.ward_recovery import grid_fix
        print("slot midpoints: P(in window) under the prior", round(100 * grid_fix.apply(), 3), "%")
    P.RICH, P.DOMAIN_DIM = True, TF.DIM
    # A fresh test seed for each model judged after a change made in light of an earlier verdict (VERDICT_SEED);
    # by default the pre-registered one, 7777, with the gate on seed 4242.
    seed = int(__import__("os").environ.get("VERDICT_SEED", C.TEST_SEED))
    gate_seed = 4242 if seed == C.TEST_SEED else seed + 1
    recs = C.records(seed)
    qtrue, qplanted = C.true_flip_points(recs), C.planted_flip_points(recs)
    for s in seeds:
        t0 = time.time()
        decide = P.decide_records(load(run / s / "state.pt"), 1, "cpu")
        res = {"seed folder": s}
        res["R1 gate"] = E.gate(decide, seed=gate_seed)
        res["test seed"], res["gate seed"] = seed, gate_seed
        print(f"=== {s}: gate passed {res['R1 gate']['passed (every gap under 3 points)']}, worst {res['R1 gate']['worst']}",
              flush=True)
        readout = {d: MR.bisect_q(MR.agent_decide_q(decide, x, sig), len(x["T"])) for d, (x, sig) in recs.items()}
        dec = MR.decode(readout, seed=seed, log=lambda m: print(m, flush=True), grids=C.GRIDS)
        memo = ROOT / ".cache" / "mix_xl" / f"{run.name}_{s}.json"
        memo.parent.mkdir(parents=True, exist_ok=True)
        ew = MR.edges_and_weights(decide, memo=str(memo))
        sc = C.score_v2(dec, ew, readout, qtrue, qplanted, gate=res["R1 gate"])
        res.update({"decoded": dec, "edges and weights": ew, "score": sc,
                    "flip points": {k: [None if v != v else float(v) for v in a] for k, a in readout.items()}})
        for k in ("R1 gate", "R2 structure", "R3 parameters", "R4 closer to the truth than every planted error",
                  "R5 calibration", "CBN recovered"):
            print(f"  {k}: {sc[k]}", flush=True)
        print("  parameters: " + ", ".join(f"{p} {v['recovered']}" for p, v in sc["parameters"].items()), flush=True)
        print("  planted failing: " + str([k for k, v in sc["planted"].items() if not v["passes"]]), flush=True)
        print("  calibration: " + str({k: (v["slope"], v["median exact gap"]) for k, v in sc["calibration by domain"].items()}),
              flush=True)
        if sc["CBN recovered"]:
            res["generalisation"] = E.generalisation(decide)
            for k, v in res["generalisation"].items():
                print(f"  OOD {k:52s} agent {v['agent']:5.1f}  reader {v['true reader']:5.1f}  gap {v['gap']:+5.1f}  "
                      f"counts {v['counts (trivial policies fail)']}  passed {v['passed']}", flush=True)
        else:
            print("  CBN not recovered: no test of new sizes; combinatorial generalisation only", flush=True)
            res["combinatorial generalisation"] = E.generalisation(decide, kinds="combinatorial")
            for k, v in res["combinatorial generalisation"].items():
                print(f"  COMB {k:44s} agent {v['agent']:5.1f}  reader {v['true reader']:5.1f}  gap {v['gap']:+5.1f}  "
                      f"counts {v['counts (trivial policies fail)']}  passed {v['passed']}", flush=True)
        tag = "" if seed == C.TEST_SEED else f"_test{seed}"
        MR.save(str(pathlib.Path(__file__).with_name(f"agent_{run.name}_{s}{tag}.json")), res)
        print(f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
