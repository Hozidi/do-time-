"""mix_xl on Modal (20 Dec 2026, paper/E_ward_recovery/PREREGISTRATION.md): a bigger WardPFN (d 512, 8 layers, ff 2048; 26.5M
parameters) trained from scratch on the rich mixture family (causal_worlds/ward_recovery/mix_family.draw_sigma_rich), 4,096 records a
step, 6 data workers on 8 cores. Validation every 10 minutes on records nobody trains on; a seed stops after two
passing checks in a row (at least 60 minutes in) or at its cap. Checkpoints every 10 minutes; the same command with the
same --run-id and a longer --minutes carries a run on from its checkpoint.

  pilot:  modal run --detach training/train_appendix_E.py --seeds 0 --minutes 60
  full:   modal run --detach training/train_appendix_E.py --run-id RUN --seeds 0,1,2 --minutes 240
  fetch:  modal volume get lcw-results tod_pfn/RUN

The gate, the CBN recovery and (only if recovered) the generalisation test run afterwards on a laptop:
paper/E_ward_recovery/score_agent.py.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.5", "scipy==1.15.2")
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-xl", image=image)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)


XL = dict(d=512, layers=8, heads=8, ff=2048, lr=3e-4, warmup=1000, records=4096, min_minutes=60.0, schedule_minutes=240.0, ckpt_minutes=10.0,
          val_minutes=10.0, workers=6, family="told_mix_rich", log_every=500)
# Fine-tuning mix_xl (20 Dec, after its verdict: body side under-confident; paper/E_ward_recovery/PREREGISTRATION.md, amendment): from the
# 240-minute weights, a fresh optimiser, the focus family (more of the body, light-and-body and light-and-clocks
# readout pairs) and a log loss on the dose event added to the time loss. Same held-out set, same validation.
FT = dict(XL, lr=1e-4, warmup=200, min_minutes=30.0, family="told_mix_focus", dose_loss_weight=1.0)


# Version-3 readout (20 Dec, paper/E_ward_recovery/PREREGISTRATION.md amendment 2): recovery domains where the stated chance matters, the
# focus family weighted to them, the dose-event loss, on an H100 with more data workers.
FT3 = dict(FT, family="told_mix_focus3", workers=14)
MODES = {"xl": ("mix_xl", "v1", "validation_cache_v1.pkl"), "ft": ("mix_xl_ft", "v1", "validation_cache_v1.pkl"),
         "ft3": ("mix_xl_ft3", "v3", "validation_cache_v3.pkl")}


def _run(run_id: str, seed: int, minutes: float, mode: str = "xl") -> dict:
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds.ward_recovery import mix_recovery as MR, mix_train as MT, told_family as TF
    from causal_worlds import time_of_day_world as W
    arm, domains, cache = MODES[mode]
    MR.use_domains(domains)
    base = f"/results/tod_pfn/{run_id}/mix_xl" + (f"_seed{seed}" if seed else "")
    out = base + arm[len("mix_xl"):]
    os.makedirs(out, exist_ok=True)
    res_vol.reload()
    log = lambda m: print(f"[{arm}{f' seed {seed}' if seed else ''} {time.strftime('%H:%M:%S')}] {m}", flush=True)
    W.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    P.RICH, P.DOMAIN_DIM = True, TF.DIM
    torch.backends.cuda.matmul.allow_tf32 = True
    if mode == "xl":
        opts = dict(XL, seed=seed, minutes=minutes)
    else:
        if not os.path.exists(f"{base}/state.pt"):
            raise FileNotFoundError(f"nothing to fine-tune: {base}/state.pt")
        opts = dict(FT if mode == "ft" else FT3, seed=10 + seed, minutes=minutes, schedule_minutes=minutes,
                    init_from=f"{base}/state.pt")
    vc = f"/results/tod_pfn/shared/{cache}"
    if not os.path.exists(vc):
        log(f"no validation records at {vc} yet: drawing them here first (about 10 minutes, once)")
    model, st = MT.train_mix(opts, "cuda", out, log=log, commit=res_vol.commit, val_cache=vc)
    res = {"arm": arm, "seed": seed, "opts": opts, "domains": domains, "steps": st["step"],
           "minutes": round(st["minutes"], 1), "stopped": st["stopped"], "curve": st["curve"],
           "validation": st["validation"]}
    with open(f"{out}/result.json", "w") as f:
        json.dump(res, f, indent=1)
    res_vol.commit()
    log(f"done: {st['stopped']}, step {st['step']}, {st['minutes']:.1f} min")
    return {"seed": seed, "stopped": st["stopped"], "steps": st["step"], "minutes": round(st["minutes"], 1)}


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=5 * 60 * 60, cpu=8.0, memory=16384,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def run_xl(run_id: str, seed: int, minutes: float, mode: str = "xl") -> dict:
    return _run(run_id, seed, minutes, mode)


@app.function(gpu="H100", volumes={"/results": res_vol}, timeout=4 * 60 * 60, cpu=16.0, memory=32768,
              retries=modal.Retries(max_retries=1, initial_delay=5.0))
def run_xl_h100(run_id: str, seed: int, minutes: float, mode: str = "xl") -> dict:
    return _run(run_id, seed, minutes, mode)


@app.function(volumes={"/results": res_vol}, timeout=6 * 60 * 60, cpu=0.125)
def world3_xl(run_id: str, seeds: list, minutes: float, mode: str = "xl", gpu: str = "l4") -> list:
    """One function owns every seed; xl() spawns it, so it belongs to the detached app, not the terminal."""
    fn = run_xl_h100 if gpu == "h100" else run_xl
    return list(fn.starmap([(run_id, int(s), float(minutes), mode) for s in seeds], return_exceptions=True))


@app.local_entrypoint()
def xl(seeds: str = "0", minutes: float = 60.0, run_id: str = "", finetune: bool = False, mode: str = "",
       gpu: str = "l4"):
    mode = mode or ("ft" if finetune else "xl")
    if mode != "xl" and not run_id:
        raise SystemExit("fine-tuning needs --run-id of the run whose weights to start from")
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-xl"
    sl = [s.strip() for s in seeds.split(",") if s.strip()]
    arm = MODES[mode][0]
    print(f"run {rid}: {arm} on {gpu}, seeds {sl}, cap {minutes:.0f} min each (stops earlier if validation passes twice)")
    print(f"to carry on or extend: modal run --detach training/train_appendix_E.py --run-id {rid} --seeds {seeds} --minutes M "
          f"--mode {mode} --gpu {gpu}")
    call = world3_xl.spawn(rid, sl, minutes, mode, gpu)
    print(f"spawned {call.object_id}: it now runs on Modal by itself; closing this terminal does not stop it")
    print(f"progress (small, any time): modal volume get lcw-results tod_pfn/{rid}/{arm}/progress.json "
          f"progress_{arm}.json")
    print(f"fetch when done: modal volume get lcw-results tod_pfn/{rid}/{arm}")
