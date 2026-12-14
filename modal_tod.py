"""
The Richens & Everitt language-model experiment on Modal: Qwen3-14B-Base agents (LoRA) trained from the outcome
alone in the time-of-day world (causal_worlds/time_of_day_llm.py), then frozen, tested in wards they never trained
in, and probed by interventions. The agent never sees the true time: each record's training signal is only whether
giving the dose then would have been on time.

  modal run --detach modal_tod.py --pilot                    # robust arm, 40 steps, 3 wards: at most $1
  modal run --detach modal_tod.py --arms clean,robust --seeds 0,1,2 --minutes 25 --probe-seeds 0
  modal run --detach modal_tod.py --arms clean,robust --seeds 0,1,2 --minutes 25 --probe-seeds 0 --run-id RUN
                                                             # the same command with --run-id carries on after a stop
  modal volume get lcw-results tod/RUN                        # raw per-episode results, curves, adapters

Every agent saves its adapter, optimiser and curve every 5 minutes, and every test ward and every probe as soon as
it is done, in the lcw-results volume. A container that dies is retried once and resumes; relaunching with the same
--run-id resumes too. Each container stops itself when its own spending (GPU + CPU + memory, counted across
attempts) reaches --cap dollars. One orchestrator owns all the agents, so with --detach they keep running after
the terminal disconnects.

History: two GRPO pilots of Qwen3-4B-Base on an L4 stalled (docs/tod_llm_predictions.md), hence outcome training
and the larger model. GRPO is still available (objective="grpo").

Budget for the whole experiment: $22, of which about $0.45 went on the smoke run and the two GRPO pilots. Worst case
with the default caps: pilot $1 + 6 agents x $3 = $19.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy==2.2.5",
                 "scipy==1.15.2", "networkx>=3.2", "huggingface_hub[hf_transfer]==0.30.2")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-tod", image=image)
hf_vol = modal.Volume.from_name("lcw-hf-cache", create_if_missing=True)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)
# Modal bills GPU, CPU and memory separately, per second, on what a container requests. One container here:
# L4 $0.000222 + 2 cores x $0.0000131 + 16 GiB x $0.00000222 = $0.000284 a second, about $1.02 an hour.
GPU = "H100"
COST_PER_SEC = 0.001192 + 2 * 0.0000131 + 32 * 0.00000222   # H100 at the higher of the listed rates, 2 cores, 32 GiB
COST_PER_SEC_L4 = 0.000222 + 2 * 0.0000131 + 16 * 0.00000222  # L4, 2 cores, 16 GiB: for small models, long runs

MAIN_MODEL, SMOKE_MODEL = "Qwen/Qwen3-14B-Base", "Qwen/Qwen3-0.6B-Base"
FULL = dict(model=MAIN_MODEL, objective="outcome", lr=1e-4, batch=32, group=8, micro_batch=16, steps=400, warmup=10,
            max_minutes=25.0, ckpt_minutes=5.0, log_every=10, entropy=0.0, lora_r=16, eval_n=500, eval_seed=12345,
            eval_mb=32, balanced=False, collapse_guard=True,
            probe_n=200, probe_seed=777, wards="", cap=3.0)
PILOT = dict(FULL, steps=40, max_minutes=8.0, eval_n=100, cap=1.0,
             wards="normal|server +3 h (four clocks wrong)|EHR clock drifts +3 h")
SMOKE = dict(FULL, model=SMOKE_MODEL, steps=3, batch=8, group=4, micro_batch=4, max_minutes=3.0, eval_n=16,
             probe_n=8, cap=0.2, wards="normal|server +3 h (four clocks wrong)")


@app.function(volumes={"/cache": hf_vol}, timeout=45 * 60, cpu=2)
def download(model_name: str):
    from huggingface_hub import snapshot_download
    snapshot_download(model_name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
    hf_vol.commit()
    return model_name


# Money guards: a container can never run past 2 hours; one automatic retry only (it resumes, and the cap counts
# time across attempts).
@app.function(gpu=GPU, volumes={"/cache": hf_vol, "/results": res_vol}, timeout=2 * 60 * 60, memory=32768, cpu=2.0,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def run_agent(arm: str, seed: int, run_id: str, opts: dict, probe: bool):
    from causal_worlds.time_of_day_run import run_agent as run
    res_vol.reload()
    if opts.get("init_run"):                     # continue this arm and seed's agent from an earlier run
        opts = dict(opts, init_from=f"/results/tod/{opts['init_run']}/{arm}_s{seed}")
    try:
        return run(arm, seed, f"/results/tod/{run_id}/{arm}_s{seed}", opts, probe, "cuda", COST_PER_SEC,
                   commit=res_vol.commit)
    finally:
        res_vol.commit()


@app.function(gpu="L4", volumes={"/cache": hf_vol, "/results": res_vol}, timeout=10 * 60 * 60, memory=16384,
              cpu=2.0, retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def run_agent_l4(arm: str, seed: int, run_id: str, opts: dict, probe: bool):
    """The same agent on an L4: cheaper per hour, for a small model trained for many hours."""
    from causal_worlds.time_of_day_run import run_agent as run
    res_vol.reload()
    if opts.get("init_run"):
        opts = dict(opts, init_from=f"/results/tod/{opts['init_run']}/{arm}_s{seed}")
    try:
        return run(arm, seed, f"/results/tod/{run_id}/{arm}_s{seed}", opts, probe, "cuda", COST_PER_SEC_L4,
                   commit=res_vol.commit)
    finally:
        res_vol.commit()


@app.function(volumes={"/results": res_vol}, timeout=12 * 60 * 60, cpu=0.125, memory=256)
def orchestrate(jobs: list, run_id: str, opts: dict):
    fn = run_agent_l4 if opts.get("gpu") == "L4" else run_agent
    outs = list(fn.starmap([(a, s, run_id, opts, p) for a, s, p in jobs], return_exceptions=True))
    report = {f"{a}_s{s}": (o if isinstance(o, dict) else {"error": repr(o)}) for (a, s, _), o in zip(jobs, outs)}
    res_vol.reload()
    with open(f"/results/tod/{run_id}/report.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
    res_vol.commit()
    return report


def _fmt(report: dict) -> str:
    lines, total = [], 0.0
    for k, r in report.items():
        if "error" in r:
            lines.append(f"{k}: FAILED {r['error']}")
            continue
        total += r["spent_dollars"]
        if r.get("stopped_by"):
            lines.append(f"{k}: stopped by {r['stopped_by']}")
        lines.append(f"{k}: {r['steps']} steps at {r['sec_per_step']} s each; last 20 steps: mean reward "
                     f"{r['train_tail']['reward']:+.3f}, greedy accuracy {r['train_tail']['greedy_accuracy']:.3f}; "
                     f"${r['spent_dollars']:.2f} in {r['attempts']} attempt(s)")
        g = r.get("gate_last")
        if g:
            lines.append(f"   gate: {'CERTIFIED at step ' + str(r['certified_at_step']) if r.get('certified_at_step') else 'not certified'}"
                         f" (last check at step {g['step']}; accuracy agent / reference doctor by kind of break)")
            for kind, v in g["rows"].items():
                lines.append(f"     {kind:30s} {v['agent']:.3f} / {v['robust ideal']:.3f}")
        for ward, row in r["error_pct"].items():
            lines.append(f"   {ward:45s} agent {row['agent']:5.1f}%  | vote {row['majority vote']:5.1f}  "
                         f"robust ideal {row['robust Bayes']:5.1f}  clean ideal {row['clean Bayes']:5.1f}  "
                         f"EHR rule {row['trust the EHR']:5.1f}  aware ideal {row['aware Bayes']:5.1f}  "
                         f"always no {row.get('always no', float('nan')):5.1f}")
        if r.get("probe_follow_at_3h"):
            lines.append("   follow rate at +-3 h (1 = follows the moved cue, 0 = ignores it):")
            agents = list(r["probe_follow_at_3h"])
            for p in r["probe_follow_at_3h"]["agent"]:
                lines.append(f"     {p:35s} " + "  ".join(f"{a} {r['probe_follow_at_3h'][a][p]:.2f}" for a in agents))
    lines.append(f"total spent: about ${total:.2f}")
    return "\n".join(lines)


@app.local_entrypoint()
def main(smoke: bool = False, pilot: bool = False, arms: str = "clean,robust", seeds: str = "0,1,2",
         probe_seeds: str = "0", minutes: float = 0.0, steps: int = 0, cap: float = 0.0, run_id: str = "",
         lr: float = 0.0, init_run: str = "", server_share: float = 0.0, gate_every: int = 0, world: int = 1,
         micro_batch: int = 0, model: str = "", gpu: str = ""):
    opts = dict(SMOKE if smoke else PILOT if pilot else FULL)
    if minutes:
        opts["max_minutes"] = float(minutes)
    if steps:
        opts["steps"] = int(steps)
    if cap:
        opts["cap"] = float(cap)
    if lr:
        opts["lr"] = float(lr)
    if init_run:
        opts["init_run"] = init_run
    if server_share:
        opts["server_share"] = float(server_share)
    if gate_every:
        opts["gate_every"] = int(gate_every)
    if world != 1:                               # world 2: the gate is Richens & Everitt's own condition
        opts["world"], opts["gate_reference"] = int(world), "aware"
    if micro_batch:
        opts["micro_batch"] = int(micro_batch)
    if model:
        opts["model"] = model
    if gpu:
        assert gpu in ("H100", "L4"), "--gpu is H100 or L4"
        opts["gpu"] = gpu
    arm_list = ["robust"] if pilot else [a.strip() for a in arms.split(",") if a.strip()]
    seed_list = [0] if (smoke or pilot) else [int(s) for s in seeds.split(",")]
    probe_list = {0} if smoke else set() if pilot else {int(s) for s in probe_seeds.split(",") if s.strip()}
    for a in arm_list:
        assert a in ("clean", "robust"), f"unknown arm {a}"
    jobs = [(a, s, s in probe_list) for a in arm_list for s in seed_list]
    tag = ("-smoke" if smoke else "-pilot" if pilot else "-cont" if init_run else "") + (f"-w{world}" if world != 1 else "")
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-tod" + tag
    flags = "--smoke" if smoke else "--pilot" if pilot else f"--arms {','.join(arm_list)} --seeds {seeds} --probe-seeds {probe_seeds}"
    print(f"run {rid}: {opts['model']}; agents {[f'{a}_s{s}' for a, s, _ in jobs]}; cap ${opts['cap']} each; "
          f"results land in volume lcw-results under tod/{rid}/")
    print(f"to carry on after an interruption: modal run --detach modal_tod.py {flags} --run-id {rid}"
          + (f" --minutes {minutes:g}" if minutes else "") + (f" --steps {steps}" if steps else "")
          + (f" --cap {cap:g}" if cap else "") + (f" --lr {lr:g}" if lr else "")
          + (f" --init-run {init_run}" if init_run else "") + (f" --server-share {server_share:g}" if server_share else "")
          + (f" --gate-every {gate_every}" if gate_every else "") + (f" --world {world}" if world != 1 else "")
          + (f" --micro-batch {micro_batch}" if micro_batch else "") + (f" --model {model}" if model else "")
          + (f" --gpu {gpu}" if gpu else ""))
    download.remote(opts["model"])
    report = orchestrate.remote(jobs, rid, opts)
    print(_fmt(report))
    print(f"\nfetch everything with: modal volume get lcw-results tod/{rid}")
