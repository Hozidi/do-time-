"""Rescore R2 to R5 of the two recovered agents against the corrected reader (1-minute grid at midpoints, stuck
interventions fixed), using their saved flip points and edge readings."""
import pathlib, sys, json, time, numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]), str(pathlib.Path(__file__).resolve().parent)]
CKPT = pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / "appendix_E"
from causal_worlds import time_of_day_world as w
from causal_worlds.ward_recovery import mix_criteria as C, mix_recovery as MR, mix_eval as E, told_family as TF
w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0)); MR.use_domains("v3")
from audit_grid_and_stuck_sensor import fixed_ll, set_grid
set_grid(True); TF.loglik = fixed_ll
out = {}
for f, seed in (("agent_posterior_4242.json", 7793),
                ("agent_posterior_4243.json", 7795)):
    t0 = time.time()
    r = json.load(open(pathlib.Path(__file__).with_name(f)))
    readout = {k: np.array([np.nan if v is None else v for v in vals]) for k, vals in r["flip points"].items()}
    recs = C.records(seed); qt, qp = C.true_flip_points(recs), C.planted_flip_points(recs)
    print(f, f"truth and planted flip points on the fine grid ({(time.time()-t0)/60:.1f} min)", flush=True)
    dec = MR.decode(readout, seed=seed, log=lambda m: None, grids=C.GRIDS)
    print(f"decoded ({(time.time()-t0)/60:.1f} min):", dec["theta"], flush=True)
    sc = C.score_v2(dec, r["edges and weights"], readout, qt, qp, gate=r["R1 gate"])
    keys = ["R1 gate", "R2 structure", "R3 parameters", "R4 closer to the truth than every planted error", "R5 calibration", "CBN recovered"]
    print({k: sc[k] for k in keys}, flush=True)
    print("  R5:", {k.split(": ")[1]: (v["slope"], v["slope (registered: agent on truth)"], v["median exact gap"]) for k, v in sc["calibration by domain"].items()}, flush=True)
    print("  planted failing:", [k for k, v in sc["planted"].items() if not v["passes"]], flush=True)
    print("  params off:", {p: v["recovered"] for p, v in sc["parameters"].items() if not v["within tolerance"]}, flush=True)
    out[f] = {"decoded": dec["theta"], "score": {k: sc[k] for k in keys}, "calibration": sc["calibration by domain"]}
    json.dump(out, open(pathlib.Path(__file__).with_suffix(".json"), "w"), indent=1, default=str)
