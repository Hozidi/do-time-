"""Trainer for the mix_xl run (20 Dec 2026): a bigger WardPFN, from scratch, on the rich mixture family
(mix_family.draw_sigma_rich), one record at a time. See paper/E_ward_recovery/PREREGISTRATION.md.

* Data: worker processes draw the batches, so the GPU does not wait (each worker its own seed stream).
* Objective: cross-entropy on the 5-minute slot of the true time, as in time_of_day_pfn.train_pfn.
* Schedule: warm-up by steps, then cosine by elapsed time over the cap, down to a tenth of the peak.
* Checkpoints every ckpt_minutes, resumed from if present (minutes already spent count against the cap).
* Validation every val_minutes on records nobody trains on (mix_criteria.VALIDATION_SEED and a gate seed): the gate
  (R1), the planted-error comparison (R4) and the calibration (R5). Training stops once all three pass on two
  checks in a row after min_minutes, or at the cap. The test records used for the verdict are different again.
"""
from __future__ import annotations

import math
import json
import os
import pickle
import time
from typing import Callable, Dict

import numpy as np
import torch

from . import mix_criteria as C
from . import mix_eval as E
from . import mix_recovery as MR
from .. import time_of_day_pfn as P
from .. import time_of_day_world as w

GATE_VALIDATION_SEED = 9002


class _Batches(torch.utils.data.IterableDataset):
    def __init__(self, records: int, seed: int, start: int, family: str):
        self.records, self.seed, self.start, self.family = records, seed, start, family

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        i = 0
        while True:
            rng = np.random.default_rng([self.seed, self.start, wid, i])
            i += 1
            X, T = P.draw_wards(self.records, 1, True, rng, family=self.family)
            y = (np.floor(T * 12).astype(np.int64)) % len(w.GRID)
            yield torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), torch.from_numpy(y)


class Validator:
    """Draws the validation records and the true reader's answers once (cached), then scores an agent."""

    def __init__(self, cache_path: str, n_gate: int = 600, n_flip: int = 1000, log: Callable = print):
        loaded = False
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    self.gate, self.recs, self.qtrue, self.qplanted = pickle.load(f)
                loaded = True
                log(f"validation records loaded from {cache_path}")
            except Exception as e:                      # a half-written or incompatible cache: draw it again
                log(f"could not load {cache_path} ({e!r}); drawing the validation records again")
        if not loaded:
            t0 = time.time()
            self.gate = E.gate_cache(n_gate, GATE_VALIDATION_SEED)
            self.recs = C.records(C.VALIDATION_SEED, n_flip)
            self.qtrue = C.true_flip_points(self.recs)
            self.qplanted = C.planted_flip_points(self.recs)
            with open(cache_path + ".tmp", "wb") as f:
                pickle.dump((self.gate, self.recs, self.qtrue, self.qplanted), f)
            os.replace(cache_path + ".tmp", cache_path)
            log(f"validation records drawn and cached ({(time.time() - t0) / 60:.1f} min)")

    def __call__(self, decide: Callable) -> Dict:
        g = E.gate_from_cache(decide, self.gate)
        readout = {d: MR.bisect_q(MR.agent_decide_q(decide, x, sig), len(x["T"])) for d, (x, sig) in self.recs.items()}
        r4 = C.planted_test(readout, self.qtrue, self.qplanted, boot=500)
        r5 = C.calibration(readout, self.qtrue)
        return {"gate passed": g["passed"], "gate worst": g["worst"],
                "R4 passed": all(v["passes"] for v in r4.values()),
                "R4 failing": [k for k, v in r4.items() if not v["passes"]],
                "R5 passed": all(v["passes"] for v in r5.values()) and len(r5) > 0,
                "R5": {k: [v["slope"], v["median exact gap"]] for k, v in r5.items()},
                "all passed": bool(g["passed"] and all(v["passes"] for v in r4.values())
                                   and all(v["passes"] for v in r5.values()) and len(r5) > 0)}


def train_mix(opts: Dict, device: str, out: str, log: Callable = print, commit: Callable = lambda: None,
              val_cache: str = None):
    """Returns (model, state). opts: d, layers, heads, ff, lr, warmup, records, minutes, min_minutes, ckpt_minutes,
    val_minutes, workers, seed, family."""
    torch.manual_seed(opts["seed"])
    model = P.build_model(opts["d"], opts["layers"], opts["heads"], opts["ff"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=opts.get("weight_decay", 0.0))
    state = {"step": 0, "minutes": 0.0, "curve": [], "validation": [], "passes in a row": 0, "stopped": None}
    ck = os.path.join(out, "state.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        state.update({k: st[k] for k in state if k in st})
        log(f"resumed at step {state['step']}, {state['minutes']:.1f} min spent")
    elif opts.get("init_from"):                       # fine-tuning: another run's weights, a fresh optimiser and clock
        model.load_state_dict(torch.load(opts["init_from"], map_location=device, weights_only=False)["model"])
        log(f"started from the weights in {opts['init_from']}")
    os.makedirs(out, exist_ok=True)
    vc = val_cache or os.path.join(out, "validation_cache.pkl")  # shared across seeds and runs when given
    os.makedirs(os.path.dirname(vc), exist_ok=True)
    validator = Validator(vc, log=log)
    commit()

    def save():
        torch.save(dict(state, model=model.state_dict(), opt=opt.state_dict(), opts=dict(opts)), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
        commit()

    def validate():
        model.eval()
        with torch.no_grad():
            v = validator(P.decide_records(model, 1, device))
        model.train()
        v.update(step=state["step"], minutes=round(state["minutes"], 1))
        state["validation"].append(v)
        state["passes in a row"] = state["passes in a row"] + 1 if v["all passed"] else 0
        log(f"  validation at {v['minutes']} min (step {v['step']}): gate {v['gate passed']} (worst {v['gate worst']['gap']:+.1f}), "
            f"R4 {v['R4 passed']} {v['R4 failing'][:4]}, R5 {v['R5 passed']} {v['R5']}")
        try:                                          # a small file to fetch mid-run (state.pt is ~300 MB)
            with open(os.path.join(out, "progress.json"), "w") as f:
                json.dump({"step": state["step"], "minutes": round(state["minutes"], 1), "curve": state["curve"][-50:],
                           "validation": state["validation"]}, f, indent=1, default=float)
            commit()
        except Exception as e:
            log(f"could not write progress.json ({e!r})")

    if state["stopped"] == "time cap" and state["minutes"] < opts["minutes"]:
        state["stopped"] = None                       # a longer cap than last time: carry on (the pilot's case)
    if state["stopped"]:
        log(f"already stopped: {state['stopped']}")
        return model, state
    loader = torch.utils.data.DataLoader(_Batches(opts["records"], opts["seed"], state["step"], opts["family"]),
                                         batch_size=None, num_workers=opts.get("workers", 0),
                                         persistent_workers=opts.get("workers", 0) > 0, prefetch_factor=4
                                         if opts.get("workers", 0) > 0 else None)
    in_win = torch.as_tensor(P.IN_WIN, device=device)
    model.train()
    t0, spent0 = time.time(), state["minutes"]
    t_ck = t_val = time.time()
    for X, y in loader:
        state["minutes"] = spent0 + (time.time() - t0) / 60
        if state["minutes"] >= opts["minutes"]:
            state["stopped"] = "time cap"
            break
        step = state["step"]
        prog = min(1.0, state["minutes"] / opts.get("schedule_minutes", opts["minutes"]))  # one schedule for pilot and full run
        lr = opts["lr"] * min(1.0, (step + 1) / opts["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(X)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        lam = opts.get("dose_loss_weight", 0.0)
        if lam:                                       # log loss on the dose event, from the model's own slot distribution
            p_in = (torch.softmax(logits.float(), -1) * in_win).sum(-1).clamp(1e-6, 1 - 1e-6)
            loss = loss + lam * torch.nn.functional.binary_cross_entropy(p_in, in_win[y])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state["step"] = step + 1
        if state["step"] % opts.get("log_every", 500) == 0:
            state["curve"].append([state["step"], round(loss.item(), 4), round(state["minutes"], 2)])
            log(f"  step {state['step']}  loss {loss.item():.3f}  lr {lr:.1e}  ({state['minutes']:.1f} min)")
        if time.time() - t_val > 60 * opts["val_minutes"]:
            validate()
            t_val = time.time()
            save()
            t_ck = time.time()
            if state["passes in a row"] >= 2 and state["minutes"] >= opts["min_minutes"]:
                state["stopped"] = "validation passed twice in a row"
                break
        elif time.time() - t_ck > 60 * opts["ckpt_minutes"]:
            save()
            t_ck = time.time()
    if state["stopped"] == "time cap" or not state["validation"] or state["validation"][-1]["step"] != state["step"]:
        validate()
    save()
    log(f"stopped: {state['stopped']} at step {state['step']}, {state['minutes']:.1f} min")
    model.eval()
    return model, state
