"""
Trains the control encoders of Sections 2.5 and 2.6 and Figure 6 on Modal (GPU L4). Only needed to retrain them.

  independent faults   clocks fail one by one at the same rate, so all four rarely shift together
  vote target          the same records and as many labels, but the label is the majority estimate, not the true time
  time encoder s1, s2  WardPFN again with seeds 1 and 2

Then twelve decision learners that start from those encoders, for the label counts of Figure 6.

  modal run --detach training/train_ward_controls.py                  # carry on with --run-id RUN
  modal volume get lcw-results tod_pfn/RUN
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
app = modal.App("lcw-ward-controls", image=image)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)

OPTS = dict(seed=0, lr=1e-3, steps=8000, warmup=200, log_every=500, ckpt_minutes=3.0, d=128, layers=4, heads=4, ff=256)
ENCODERS = {"independent faults": dict(seed=0, family="independent"),
            "vote target": dict(seed=0, target="vote"),
            "time encoder s1": dict(seed=1),
            "time encoder s2": dict(seed=2)}
ENCODER_MINUTES = 40.0          # the robust WardPFN took about 20 minutes for 8000 steps
LEARNER_MINUTES = 5.0
LEARNER_STEPS = 4000
EVAL_STEPS = [5, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000]
LP_FT = dict(head_only_steps=200, body_lr_scale=0.1)
LEARNERS = [("vote target", 0), ("time encoder s1", 1), ("time encoder s2", 2)]     # (start, learner seed)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=60 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def train_encoder(name: str, run_id: str, steps: int):
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    out = f"/results/tod_pfn/{run_id}/{_slug(name)}"
    os.makedirs(out, exist_ok=True)
    res_vol.reload()
    log = lambda m: print(f"[{name} {time.strftime('%H:%M:%S')}] {m}", flush=True)

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    if os.path.exists(f"{out}/result.json"):
        log("already done")
        return json.load(open(f"{out}/result.json"))
    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    opts = dict(OPTS, steps=steps, k=24, wards=64, max_minutes=ENCODER_MINUTES, **ENCODERS[name])
    log(f"training: {ENCODERS[name]}")
    model, state = P.train_pfn(True, opts, "cuda", log, checkpoint, state)
    state["model"] = model.state_dict()
    checkpoint(state)
    log("testing in 12 wards, probing, and the zero-shot gate on four decisions")
    gate = P.gate_records()
    zero = {}
    for task in P.TASKS:
        passed, rows = P.gate_check(model, task, gate, "cuda")
        zero[task] = {"gate": passed, "kinds": rows}
    res = {"name": name, "opts": {k: v for k, v in opts.items() if k != "eval_steps"}, "steps": state["step"],
           "curve": state["curve"], "error_pct": P.evaluate_pfn(model, 25, "cuda", 500, 0),
           "probes": P.probe_pfn(model, 25, "cuda", 200, 777), "zero_shot_gate": zero}
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    res_vol.commit()
    return json.load(open(f"{out}/result.json"))      # plain Python, so the laptop can read it whatever its numpy


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=20 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def train_learner(start: str, task: str, run_id: str, steps: int, seed: int):
    """One decision learner, outcomes of `task` only, LP-FT from the weights of encoder `start`; gate along the way."""
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    out = f"/results/tod_pfn/{run_id}/learners/{_slug(start)}/{_slug(task)}"
    os.makedirs(out, exist_ok=True)
    res_vol.reload()
    log = lambda m: print(f"[from {start} | {task} {time.strftime('%H:%M:%S')}] {m}", flush=True)
    if os.path.exists(f"{out}/history.json"):
        return json.load(open(f"{out}/history.json"))
    init = torch.load(f"/results/tod_pfn/{run_id}/{_slug(start)}/state.pt", weights_only=False)["model"]
    gate = P.gate_records()

    def history(model):
        passed, rows = P.gate_check(model, task, gate, "cuda")
        return {"gate": passed, "kinds": rows}

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    opts = dict(OPTS, steps=steps, k=24, wards=64, objective="dose", task=task, eval_steps=EVAL_STEPS, seed=seed,
                max_minutes=LEARNER_MINUTES, log_every=1000, **LP_FT)
    _, state = P.train_pfn(True, opts, "cuda", log, checkpoint, state, init=init, history=history)
    res = {"start": start, "task": task, "seed": seed, "steps": state["step"], "outcomes_per_step": 64 * 24,
           "history": state["history"]}
    json.dump(res, open(f"{out}/history.json", "w"), indent=1)
    res_vol.commit()
    return json.load(open(f"{out}/history.json"))     # plain Python, as above


@app.function(volumes={"/results": res_vol}, timeout=3 * 60 * 60, cpu=0.125, memory=256)
def controls(run_id: str, steps: int, learner_steps: int):
    """One function owns every part, so --detach keeps it all alive."""
    from causal_worlds import time_of_day_pfn as P
    enc = list(train_encoder.starmap([(n, run_id, steps) for n in ENCODERS], return_exceptions=True))
    done = {e["name"] for e in enc if isinstance(e, dict)}
    jobs = [(s, t, run_id, learner_steps, seed) for s, seed in LEARNERS if s in done for t in P.TASKS]
    lrn = list(train_learner.starmap(jobs, return_exceptions=True))
    return {"encoders": [e for e in enc if isinstance(e, dict)], "learners": [h for h in lrn if isinstance(h, dict)],
            "failed": [repr(e) for e in enc + lrn if not isinstance(e, dict)]}


def _n(o) -> str:
    return "-" if o is None else (f"{o / 1e6:.1f}M" if o >= 1e6 else f"{o / 1e3:.0f}k" if o >= 1e3 else str(o))


def _cleared(h) -> str:
    ok = [max(m - a for m, a in e["kinds"].values()) <= 3.0 + 1e-9 for e in h]
    first = next((e["outcomes"] for e, k in zip(h, ok) if k), None)
    good = next((h[i]["outcomes"] for i in range(len(h)) if all(ok[i:])), None)
    return f"{_n(first)} / {_n(good)}" if first is not None else "not cleared"


@app.local_entrypoint()
def main(run_id: str = "", steps: int = 8000, learner_steps: int = LEARNER_STEPS):
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-controls"
    print(f"run {rid}: control encoders and decision learners; results in volume lcw-results under tod_pfn/{rid}/")
    print(f"to carry on after an interruption: modal run --detach training/train_ward_controls.py --run-id {rid}")
    r = controls.remote(rid, steps, learner_steps)
    for f in r["failed"]:
        print("FAILED", f)
    wards = ["normal", "EHR clock drifts +3 h", "one device clock random", "server +3 h (four clocks wrong)",
             "window sensor blocked", "patient jet-lagged +6 h"]
    for e in r["encoders"]:
        print(f"\n{e['name']}: {e['steps']} steps")
        for ward in wards:
            v = e["error_pct"][ward]
            print(f"   {ward:40s} error {v['pfn']:5.1f} %   (vote {v['majority vote']:5.1f})")
        print("   follow rate at +-3 h: server {:.2f}, clock A alone {:.2f}, window light {:.2f}, body {:.2f}".format(
            e["probes"]["all four clocks (the server)"], e["probes"]["clock A alone"],
            e["probes"]["sensor 1 (window light)"], e["probes"]["sensors 2 and 3 (the body clock)"]))
        for task, z in e["zero_shot_gate"].items():
            gap = max(m - a for m, a in z["kinds"].values())
            print(f"   zero-shot gate, {task:38s} worst gap {gap:+5.1f}  {'cleared' if gap <= 3 + 1e-9 else 'not cleared'}")
    print("\nDecision learners (LP-FT), outcomes before the gate was cleared: first time / for good")
    for h in r["learners"]:
        print(f"   from {h['start']:16s} seed {h['seed']}  {h['task']:38s} {_cleared(h['history'])}")
    print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{rid}")
