"""
One agent of the time-of-day experiment, start to finish, resumable: load the model, train it by GRPO (or carry on
from the last checkpoint), test it in every ward, probe it by interventions, and return a summary. Everything is
written under `out` as it is produced:

    adapter/          the LoRA adapter (every checkpoint)
    state.pt          step, optimiser and training curve (every checkpoint)
    curve.json        per step: mean sampled reward, greedy accuracy, answer entropy
    eval/WARD.json    error % of the agent and of every comparison agent in that ward
    eval/WARD.npz     per record: true time, the agent's P(yes), the truth, every comparison agent's answer
    probe/PROBE.json  follow rates of the agent and of every comparison agent, per delta
    progress.json     spending so far (counted across attempts), steps, attempts
    log.txt           the log

modal_tod.py calls this on a GPU; the tests call it on a CPU with a tiny model.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Optional

import numpy as np

from . import time_of_day_llm as L
from . import time_of_day_world as w


def run_agent(arm: str, seed: int, out: str, opts: dict, probe: bool, device: str, cost_per_sec: float,
              commit: Optional[Callable[[], None]] = None) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    commit = commit or (lambda: None)
    os.makedirs(f"{out}/eval", exist_ok=True)
    os.makedirs(f"{out}/probe", exist_ok=True)
    logf = open(f"{out}/log.txt", "a")

    def log(s):
        line = f"[{arm} s{seed} {time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    w.set_world(opts.get("world", 1))                 # world 2: every intervention leaves its own mark
    prog_path = f"{out}/progress.json"
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"spent_sec": 0.0, "attempts": 0}
    prog["attempts"] += 1
    base_spent, t_start = prog["spent_sec"], time.time()

    def spent():
        return base_spent + time.time() - t_start

    def cost_left():
        return opts["cap"] - spent() * cost_per_sec

    def save_progress(**kw):
        prog.update(kw)
        prog["spent_sec"] = spent()
        json.dump(dict(prog, spent_dollars=round(spent() * cost_per_sec, 3)), open(prog_path, "w"), indent=1)
        commit()

    log(f"attempt {prog['attempts']}: {opts['model']}; ${spent() * cost_per_sec:.2f} of the ${opts['cap']} cap spent")
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(opts["model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    ans_ids = L.answer_token_ids(tok)
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(opts["model"], torch_dtype=torch.bfloat16, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(opts["model"])
    model.config.use_cache = False
    init = opts.get("init_from")                     # continue an agent trained in another run (its files untouched)
    if os.path.exists(f"{out}/adapter/adapter_config.json") and os.path.exists(f"{out}/state.pt"):
        model = PeftModel.from_pretrained(model, f"{out}/adapter", is_trainable=True)
        state = torch.load(f"{out}/state.pt", weights_only=False)
    elif init and os.path.exists(f"{init}/adapter/adapter_config.json") and os.path.exists(f"{init}/state.pt"):
        model = PeftModel.from_pretrained(model, f"{init}/adapter", is_trainable=True)
        state = torch.load(f"{init}/state.pt", weights_only=False)
        state["restart_at"], state["init_from"] = state["step"], init
        state.pop("collapsed", None)
        log(f"continuing the agent of {init} from its step {state['step']}")
    elif init:
        raise FileNotFoundError(f"no adapter and state to continue in {init}")
    else:
        targets = opts.get("lora_targets") or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                               "down_proj"]
        model = get_peft_model(model, LoraConfig(r=opts["lora_r"], lora_alpha=2 * opts["lora_r"], lora_dropout=0.05,
                                                 bias="none", target_modules=targets, task_type="CAUSAL_LM"))
        state = None
    if device == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    def checkpoint(st):
        model.save_pretrained(f"{out}/adapter")
        torch.save(st, f"{out}/state.pt")
        json.dump(st["curve"], open(f"{out}/curve.json", "w"))
        save_progress(step=st["step"])

    done_training = bool((state or {}).get("collapsed") or (state or {}).get("certified"))
    if (state is None or state["step"] < opts["steps"]) and not done_training and cost_left() > 0:
        how = ("outcome training" if opts.get("objective") == "outcome" else
               f"GRPO ({opts['group']} answers a prompt)")
        log(f"{how} in the {arm} world: up to {opts['steps']} steps x {opts['batch']} prompts, lr {opts['lr']}, "
            f"up to {opts['max_minutes']} min" + (", balanced draws" if opts.get("balanced") else ""))
        t_train, step0 = time.time(), (state or {}).get("step", 0)
        state = L.train_grpo(model, tok, ans_ids, arm == "robust", dict(opts, seed=seed), device, log, checkpoint,
                             state, cost_left)
        if state["step"] > step0:
            prog["sec_per_step"] = (time.time() - t_train) / (state["step"] - step0)
            for sub in ("eval", "probe"):            # the model changed: earlier test results no longer describe it
                for f in os.listdir(f"{out}/{sub}"):
                    os.remove(f"{out}/{sub}/{f}")
    model.eval()
    if device == "cuda":
        model.gradient_checkpointing_disable()

    wards = [r for r in w.TEST_REGIMES if not opts.get("wards") or r.name in opts["wards"].split("|")]
    done = {f[:-5] for f in os.listdir(f"{out}/eval") if f.endswith(".json")}

    def save_ward(name, d):
        np.savez_compressed(f"{out}/eval/{name}.npz", **{k: v for k, v in d.items() if k != "row"})
        json.dump(d["row"], open(f"{out}/eval/{name}.json", "w"))
        save_progress()

    todo = [r for r in wards if r.name not in done]
    if todo and cost_left() > 0:
        log(f"testing in {len(todo)} wards, {opts['eval_n']} records each")
        L.evaluate(model, tok, ans_ids, device, opts["eval_n"], opts["eval_seed"], wards, opts["eval_mb"], save_ward,
                   done, balanced=opts.get("balanced", False))
    table = {f[:-5]: json.load(open(f"{out}/eval/{f}")) for f in sorted(os.listdir(f"{out}/eval")) if f.endswith(".json")}

    collapsed = bool((state or {}).get("collapsed"))
    gated = bool(opts.get("gate_every"))
    certified = (state or {}).get("certified")
    if collapsed:
        log("collapsed in training: the intervention probes are skipped (they would describe a constant answer)")
    elif probe and gated and not certified:
        log("not certified by the gate: the intervention probes are skipped (they would not test the theorem)")
    if probe and not collapsed and (certified or not gated) and cost_left() > 0:
        pdone = {f[:-5] for f in os.listdir(f"{out}/probe") if f.endswith(".json")}

        def save_probe(name, row):
            json.dump(row, open(f"{out}/probe/{name}.json", "w"))
            save_progress()

        if set(L.PROBES) - pdone:
            log(f"intervention probes on {opts['probe_n']} normal-ward records")
            L.intervention_probe(model, tok, ans_ids, device, opts["probe_n"], opts["probe_seed"], opts["eval_mb"],
                                 save_probe, pdone, balanced=opts.get("balanced", False))
    probe_summary = None
    rows = {f[:-5]: json.load(open(f"{out}/probe/{f}")) for f in os.listdir(f"{out}/probe") if f.endswith(".json")}
    if rows:
        res = {}
        for p, row in rows.items():
            for agent, v in row.items():
                res.setdefault(agent, {})[p] = v
        probe_summary = L.summarise_probe(res)
    stopped = "collapsed" if collapsed else "cost cap" if cost_left() <= 0 else None
    gate = (state or {}).get("gate", [])
    save_progress(done=True, stopped_by=stopped)
    logf.close()
    curve = (state or {}).get("curve", [])
    tail = np.array(curve[-20:]) if curve else np.zeros((1, 3))
    return {"arm": arm, "seed": seed, "steps": (state or {}).get("step", 0),
            "sec_per_step": round(float(prog.get("sec_per_step", float("nan"))), 2),
            "train_tail": {"reward": round(float(tail[:, 0].mean()), 3),
                           "greedy_accuracy": round(float(tail[:, 1].mean()), 3)},
            "spent_dollars": round(spent() * cost_per_sec, 3), "attempts": prog["attempts"], "stopped_by": stopped,
            "error_pct": table, "probe_follow_at_3h": probe_summary,
            "certified_at_step": certified, "gate_last": gate[-1] if gate else None}
