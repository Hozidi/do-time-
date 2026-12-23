"""
Trains the eight models of Section 2.5, "Removing the trusted reference" and "A harder pair", on Modal (GPU L4).
Only needed to retrain them: the trained weights are in checkpoints/any_source_can_shift/.

At most one source per ward is wrong (the server, daylight or the body clock, equal chances). Four designs, 8000 steps
each on wards of 24 records:

  sources              shared faults, shifts of 2 to 6 hours (seeds 0, 1, 2)
  breaks from 1 hour   shared faults, shifts of 1 to 6 hours (seeds 0, 1, 2)
  independent faults   every clock fails on its own at the same rate, so four clocks rarely fail together (seed 0)
  present round only   shared faults, but each record holds only the present round (seed 0)

  modal run --detach training/train_any_source.py                                                     # seed 0 of all four
  modal run --detach training/train_any_source.py --seeds 1,2 --arms "sources,breaks from 1 hour"     # the other seeds
  modal run --detach training/train_any_source.py --run-id RUN                                        # carry on a run
  modal volume get lcw-results tod_pfn/RUN                                                            # fetch it
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.5", "scipy==1.15.2")
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-world3", image=image)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)

OPTS = dict(seed=0, lr=1e-3, steps=8000, warmup=200, log_every=500, ckpt_minutes=3.0, d=128, layers=4, heads=4, ff=256)
ARMS = {"sources": dict(history=(12, 9, 6, 3, 2, 1, 0)),
        "independent faults": dict(history=(12, 9, 6, 3, 2, 1, 0), family="independent"),
        "present round only": dict(history=(0,)),
        "breaks from 1 hour": dict(history=(12, 9, 6, 3, 2, 1, 0), server_min=1.0)}
MINUTES = 40.0


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=60 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def run_arm(arm: str, run_id: str, steps: int, seed: int = 0):
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    from causal_worlds import world3 as W3
    a = ARMS[arm]
    w.set_world(3, history=a["history"], server_min=a.get("server_min"))     # None: world 3's 2 hours
    out = f"/results/tod_pfn/{run_id}/{_slug(arm)}" + (f"_seed{seed}" if seed else "")   # seed 0 keeps the old name
    os.makedirs(out, exist_ok=True)
    res_vol.reload()
    log = lambda m: print(f"[{arm}{f' seed {seed}' if seed else ''} {time.strftime('%H:%M:%S')}] {m}", flush=True)
    if os.path.exists(f"{out}/result.json"):
        log("already done")
        return json.load(open(f"{out}/result.json"))

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    opts = dict(OPTS, seed=seed, steps=steps, k=24, wards=64, max_minutes=MINUTES, family=a.get("family", "sources"))
    log(f"training in world 3, {opts['family']} family, rounds {a['history']}")
    model, state = P.train_pfn(True, opts, "cuda", log, checkpoint, state)
    state["model"] = model.state_dict()
    checkpoint(state)
    pfn = {"WardPFN": P.decide_records(model, 25, "cuda")}
    log("wards, scenarios A to D, probes, gate")
    gate = P.gate_records()
    passed, rows = P.gate_check(model, P.TRAINED, gate, "cuda")
    res = {"arm": arm, "seed": seed, "steps": state["step"], "curve": state["curve"], "history": list(a["history"]),
           "wards": W3.ward_errors(pfn, told=False), "small breaks": W3.ward_errors(pfn, told=False, wards=W3.WARDS3_SMALL),
           "scenarios": W3.scenarios(pfn), "probes": W3.follow_rates(pfn),
           "gate": {"passed": passed, "kinds": rows}}
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    res_vol.commit()
    return json.load(open(f"{out}/result.json"))     # plain Python: numpy objects would not unpickle on a laptop with numpy 1


@app.function(volumes={"/results": res_vol}, timeout=3 * 60 * 60, cpu=0.125, memory=256)
def world3(run_id: str, steps: int, jobs: list):
    """One function owns every (arm, seed) job; main() spawns it, so it belongs to the detached app, not the terminal."""
    out = list(run_arm.starmap([(a, run_id, steps, sd) for a, sd in jobs], return_exceptions=True))
    return {"arms": [o for o in out if isinstance(o, dict)], "failed": [repr(o) for o in out if not isinstance(o, dict)]}


@app.local_entrypoint()
def main(run_id: str = "", steps: int = 8000, seeds: str = "0", arms: str = ""):
    names = [a.strip() for a in arms.split(",")] if arms else list(ARMS)
    assert all(a in ARMS for a in names), f"arms must be among {list(ARMS)}"
    jobs = [(a, int(sd)) for sd in seeds.split(",") for a in names]
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-world3"
    print(f"run {rid}: world 3, jobs {jobs}; results in volume lcw-results under tod_pfn/{rid}/")
    again = f' --seeds {seeds}' + (f' --arms "{arms}"' if arms else "")
    print(f"to carry on after an interruption: modal run --detach training/train_any_source.py --run-id {rid}{again}")
    # A spawned call belongs to the detached app, so closing this terminal does not stop it.
    call = world3.spawn(rid, steps, jobs)
    print(f"spawned {call.object_id}: it now runs on Modal by itself; closing this terminal or losing the connection"
          f" does not stop it")
    print("progress: modal app list (lcw-world3, detached), then modal app logs <its app id>, or the Modal dashboard")
    print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{rid}")

