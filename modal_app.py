"""
Run the experiment arms on Modal GPUs, one container per arm, with the same flags as reference/pilot.py.

  pip install modal && modal setup                                   # once
  modal run modal_app.py --smoke --arms partial,grpo                 # cheap end-to-end check on an L4
  modal run modal_app.py --goal --arms full,partial,control,base     # SFT arms, Qwen3-8B-Base on H100
  modal run modal_app.py --recipe grpo_certified --arms grpo         # the GRPO recipe that certified
  modal run modal_app.py --recipe grpo_certified --arms grpo --seed 1
  modal run modal_app.py --goal --arms grpo --resume-from RUN --eval-only --recover-cbn   # CBN recovery on a trained agent
  modal run modal_app.py --analyse-runs RUN_A,RUN_B                  # CKA across every arm of several runs
  modal volume get lcw-results / ./lcw_results                       # results, probe activations, adapters
"""
from __future__ import annotations

import json
import os
import time

import modal

from causal_worlds.experiment import (ARMS, MAIN_MODEL, SMOKE_MODEL, build_opts, format_summary, linear_cka_table,
                                      run_arm, run_tag)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0", "numpy==2.2.5",
                 "networkx>=3.2", "huggingface_hub[hf_transfer]==0.30.2")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-pilot", image=image)
hf_vol = modal.Volume.from_name("lcw-hf-cache", create_if_missing=True)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)


@app.function(volumes={"/cache": hf_vol}, timeout=45 * 60, cpu=4)
def download(model_name: str):
    from huggingface_hub import snapshot_download
    snapshot_download(model_name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt"])
    hf_vol.commit()
    return model_name


def _remote_run(arm, model_name, opts, run_id, gpu_type):
    out_dir = f"/results/{run_id}/{arm}"
    try:
        return run_arm(arm, model_name, opts, out_dir, device="cuda", gpu_type=gpu_type, on_commit=res_vol.commit)
    finally:
        res_vol.commit()


@app.function(gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, timeout=75 * 60, memory=32768)
def run_arm_h100(arm: str, model_name: str, opts: dict, run_id: str):
    return _remote_run(arm, model_name, opts, run_id, "H100")


@app.function(gpu="H100", volumes={"/cache": hf_vol, "/results": res_vol}, timeout=4 * 60 * 60, memory=32768)
def run_arm_h100_long(arm: str, model_name: str, opts: dict, run_id: str):
    return _remote_run(arm, model_name, opts, run_id, "H100")


@app.function(gpu="A100-80GB", volumes={"/cache": hf_vol, "/results": res_vol}, timeout=90 * 60, memory=32768)
def run_arm_a100(arm: str, model_name: str, opts: dict, run_id: str):
    return _remote_run(arm, model_name, opts, run_id, "A100-80GB")


@app.function(gpu="L4", volumes={"/cache": hf_vol, "/results": res_vol}, timeout=30 * 60, memory=16384)
def run_arm_l4(arm: str, model_name: str, opts: dict, run_id: str):
    return _remote_run(arm, model_name, opts, run_id, "L4")


@app.function(volumes={"/results": res_vol}, timeout=30 * 60, cpu=8, memory=32768)
def analyse(run_ids: list):
    res_vol.reload()
    entries = []
    for rid in run_ids:
        root = f"/results/{rid}"
        if os.path.isdir(root):
            entries += [(f"{a}@{run_tag(rid)}", os.path.join(root, a)) for a in sorted(os.listdir(root))
                        if os.path.exists(os.path.join(root, a, "bank.npz"))]
    table = linear_cka_table(entries)
    with open(f"/results/{run_ids[-1]}/cka_{'_'.join(run_tag(r) for r in run_ids)}.json", "w") as f:
        json.dump(table, f, indent=2)
    res_vol.commit()
    return table


@app.local_entrypoint()
def main(smoke: bool = False, arms: str = "full,partial,control,base", seed: int = 0, gpu: str = "H100",
         goal: bool = False, episodes_per_shift: int = 0, eval_episodes: int = 0, epochs: int = 0,
         grpo_iters: int = 0, analyse_runs: str = "", grpo_lr: float = 0.0, grpo_entropy: float = -1.0,
         grpo_temp: float = 0.0, grpo_explore: float = -1.0, model: str = "", resume_from: str = "",
         grpo_minutes: int = 0, resume_arm: str = "grpo", grpo_reward: str = "", warmup: int = 0,
         grpo_contexts: int = 0, grpo_group: int = 0, grpo_mode: str = "", grpo_samples: int = 0,
         grpo_decay: bool = False, grpo_decay_by: str = "", recipe: str = "", tier: str = "", world: str = "lcw_pilot_v2",
         eval_only: bool = False, recover_cbn: bool = False, train_shifts: str = ""):
    if analyse_runs:   # no training: CKA across every arm of the listed runs (e.g. seed 0 vs seed 1)
        cka = analyse.remote([r.strip() for r in analyse_runs.split(",") if r.strip()])
        print(json.dumps(cka, indent=2) if cka else "no prompt-bank activations found for those runs")
        return
    model_name = model or (SMOKE_MODEL if smoke else MAIN_MODEL)
    opts = build_opts(smoke=smoke, seed=seed, goal=goal, recipe=recipe, episodes_per_shift=episodes_per_shift,
                      eval_episodes=eval_episodes, epochs=epochs, grpo_iters=grpo_iters, grpo_lr=grpo_lr,
                      grpo_entropy=grpo_entropy, grpo_temp=grpo_temp, grpo_explore=grpo_explore,
                      grpo_minutes=grpo_minutes, grpo_reward=grpo_reward, warmup=warmup, grpo_contexts=grpo_contexts,
                      grpo_group=grpo_group, grpo_mode=grpo_mode, grpo_samples=grpo_samples, grpo_decay=grpo_decay,
                      grpo_decay_by=grpo_decay_by, eval_only=eval_only, recover_cbn=recover_cbn,
                      tier=tier, world=world, train_shifts=train_shifts,
                      init_adapter=f"/results/{resume_from}/{resume_arm}/adapter" if resume_from else "")
    if resume_from:
        opts["resumed_from"] = f"{resume_from}/{resume_arm}"
    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    for a in arm_list:
        assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"
    fn = run_arm_l4 if smoke else {"H100": run_arm_h100, "A100-80GB": run_arm_a100}[gpu]
    if not smoke and gpu == "H100" and (opts["grpo_max_minutes"] > 60 or opts.get("recover_cbn")):
        fn = run_arm_h100_long   # 4-hour limit: long GRPO, or CBN recovery after a full SFT run
    run_id = (time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if smoke else f"-seed{seed}") + ("-goal" if opts["goal"] else "")
              + (f"-{model.split('/')[-1]}" if model else ""))
    print(f"run {run_id}: {model_name}, arms {arm_list}, opts {opts}")
    download.remote(model_name)
    def arm_opts(a):   # --resume-arm same: every arm resumes from its own folder of the earlier run
        if resume_from and resume_arm == "same":
            return dict(opts, init_adapter=f"/results/{resume_from}/{a}/adapter")
        return opts
    calls = [fn.spawn(a, model_name, arm_opts(a), run_id) for a in arm_list]   # independent calls, not a client-driven map
    for a, c in zip(arm_list, calls):
        print(f"  [{a}] function call {c.object_id}; results land in volume lcw-results under {run_id}/{a}/")
    outs = []
    for c in calls:
        try:
            outs.append(c.get())
        except Exception as e:   # noqa: BLE001
            outs.append(e)
    results = [o for o in outs if isinstance(o, dict)]
    for a, o in zip(arm_list, outs):
        if not isinstance(o, dict):
            print(f"!! arm {a} failed: {o!r}")
    if results:
        print("\n" + format_summary(results))
    if len(results) > 1:
        cka = analyse.remote([run_id])
        if cka:
            print("CKA table written to the results volume")
    local = f"lcw_results_{run_id}.json"
    with open(local, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nfull results written to {local}; activations and adapters in volume 'lcw-results' under {run_id}/")
