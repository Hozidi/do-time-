"""
Experiment 1 on Modal: the latent-time PFN (one backbone; clock, delay and order-first joint heads), several seeds.

  modal run --detach modal_pfn.py --smoke                        # end-to-end check on an L4, about $0.10
  modal run --detach modal_pfn.py --seeds 0 --minutes 20         # one-seed pilot, about $0.40
  modal run --detach modal_pfn.py --seeds 0,1,2 --minutes 60     # the real run, about $1 per seed per hour
  modal run --detach modal_pfn.py --seeds 0,1,2 --run-id RUN     # carry on with a run that was interrupted
  modal volume get lcw-results pfn/RUN                          # per-task values, summaries and checkpoints

Each seed saves a checkpoint every 5 minutes in the lcw-results volume. If its container dies, Modal retries it and
it resumes from the last checkpoint; launching the same --run-id again does the same. One orchestrator function owns
all the seeds, so with --detach every seed keeps running after the terminal disconnects.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.5", "networkx>=3.2")
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-pfn", image=image)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)
# Modal bills GPU, CPU and memory separately, per second, on what a container requests. One L4 container here:
# L4 $0.000222 + 1 core x $0.0000131 + 4 GiB x $0.00000222 = $0.000244 a second, about $0.88 an hour.
COST_PER_SEC = 0.000222 + 1 * 0.0000131 + 4 * 0.00000222

FULL = dict()                  # the defaults in causal_worlds/pfn_time.default_cfg: 100k steps, capped at 80 minutes
SMOKE = dict(steps=400, max_minutes=4.0, calibrate_at=100, warmup=100, log_every=100, n_eval=64, eval_samples=8)


# Money guards: 4 GiB and 1 core are plenty for this 3M-parameter model; a container can never run past 2 hours;
# one automatic retry only (it resumes from the checkpoint, and the training cap counts time across attempts).
@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=2 * 60 * 60, memory=4096, cpu=1.0,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def train_seed(seed: int, run_id: str, overrides: dict):
    import torch
    from causal_worlds.pfn_time import default_cfg, train_and_eval
    torch.backends.cuda.matmul.allow_tf32 = False     # full fp32: sharp clocks need means accurate to 1e-4
    res_vol.reload()
    t0 = time.time()
    try:
        summ = train_and_eval(default_cfg(**overrides), seed, f"/results/pfn/{run_id}/seed{seed}", device="cuda",
                              on_commit=res_vol.commit)
    finally:
        res_vol.commit()
    summ["container_minutes_this_attempt"] = round((time.time() - t0) / 60, 1)
    return summ


@app.function(volumes={"/results": res_vol}, timeout=5 * 60 * 60, cpu=0.125, memory=256)
def orchestrate(seeds: list, run_id: str, overrides: dict):
    outs = list(train_seed.starmap([(s, run_id, overrides) for s in seeds], return_exceptions=True))
    report = {str(s): (o if isinstance(o, dict) else {"error": repr(o)}) for s, o in zip(seeds, outs)}
    res_vol.reload()
    with open(f"/results/pfn/{run_id}/report.json", "w") as f:
        json.dump(report, f, indent=1)
    res_vol.commit()
    return report


def _fmt(report: dict) -> str:
    lines = []
    for s, r in report.items():
        if "error" in r:
            lines.append(f"seed {s}: FAILED {r['error']}")
            continue
        lines.append(f"seed {s}: {r['steps_done']} steps in {r['train_minutes']} min")
        for N, c in r["crossover"].items():
            lines.append(f"   crossover, {N} events: learned {c['learned']} tau, theory {c['theory']} tau; "
                         f"joint head {c['joint_gap_to_exact']} nats above the exact posterior")
        for k, b in r.get("bridge", {}).items():
            lines.append(f"   downstream anchor, {k} head: {b['mean_gap']} nats above exact, slope "
                         f"{b['slope_vs_log_tau_over_sigma_a']} per unit of ln(tau/sigma_a)")
        for fam, o in r.get("order", {}).items():
            lines.append(f"   {fam}, noisy clocks: order violations " +
                         ", ".join(f"{k} {v['violations']}" for k, v in o.items()) + " | marginal CRPS " +
                         ", ".join(f"{k} {v['crps']}" for k, v in o.items()))
        lines.append(f"   container time this attempt {r['container_minutes_this_attempt']} min, about "
                     f"${r['container_minutes_this_attempt'] * 60 * COST_PER_SEC:.2f} (GPU + CPU + memory)")
    return "\n".join(lines)


@app.local_entrypoint()
def main(seeds: str = "0,1,2", smoke: bool = False, run_id: str = "", minutes: float = 0.0):
    seed_list = [int(s) for s in seeds.split(",")] if not smoke else [0]
    tag = "-pfn-smoke" if smoke else (f"-pfn-pilot{minutes:g}m" if minutes else "-pfn")
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + tag
    overrides = dict(SMOKE if smoke else FULL)
    if minutes:
        overrides["max_minutes"] = float(minutes)          # the step count is fitted to this cap after 300 steps
    print(f"run {rid}: seeds {seed_list}; results land in volume lcw-results under pfn/{rid}/")
    print(f"to carry on after an interruption: modal run --detach modal_pfn.py --seeds "
          f"{','.join(map(str, seed_list))} --run-id {rid}" + (" --smoke" if smoke else "") +
          (f" --minutes {minutes:g}" if minutes else ""))
    report = orchestrate.remote(seed_list, rid, overrides)
    print(_fmt(report))
    print(f"\nfetch everything with: modal volume get lcw-results pfn/{rid}")
