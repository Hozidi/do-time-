"""
The PFN arm of the time-of-day experiment on Modal (causal_worlds/time_of_day_pfn.py): WardPFN trained on the god
clock over synthetic wards of world 2, then tested in the twelve test wards against the majority vote and the EHR
rule (the ideal doctors' errors on the same records come from w.error_table(500, 0), computed on CPU).

  modal run --detach modal_tod_pfn.py                    # three arms in parallel on L4s, about 20 minutes, about $1
  modal run --detach modal_tod_pfn.py --run-id RUN       # carries on after an interruption
  modal volume get lcw-results tod_pfn/RUN               # results and checkpoints

Experiment D (from understanding time to deciding), reusing the time encoder of a finished WardPFN run:

  modal run --detach modal_tod_pfn.py --decisions-only --time-run 20261213-015829-tod-pfn

Follow-up of an Experiment D run: the seven pretrained starts again with LP-FT (head alone for 200 steps, then the
body at a tenth of the learning rate), and the probes of the learners from scratch (CPU). About 8 minutes and $0.35.

  modal run --detach modal_tod_pfn.py --followup-only --run-id 20261213-025746-tod-decisions --time-run 20261213-015829-tod-pfn

Seeds 1 and 2 for the learners from scratch and from the time encoder (LP-FT), and an outcome-only learner trained
without breaks (the necessity contrast), with their probes. 17 learners, about 12 minutes and $0.75.

  modal run --detach modal_tod_pfn.py --seeds-only --run-id 20261213-025746-tod-decisions --time-run 20261213-015829-tod-pfn

Eleven decision learners on L4s, each trained on one decision's outcomes only, 4000 steps of 1,536 outcomes, with
the gate checked along the way: four from scratch, four from the time encoder's weights, three from the weights of
the decision agent (the learner from scratch on the dose schedule). About 10 minutes and $0.60; each learner stops
after 5 minutes of training whatever happens.

Arms: robust (training wards from the training family of interventions, 24 records per ward), robust read one
record at a time (no ward context), clean (no intervention ever). Each saves a checkpoint every 3 minutes and resumes.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from typing import Dict

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.5", "scipy==1.15.2", "networkx>=3.2")
    .add_local_python_source("causal_worlds")
)
app = modal.App("lcw-tod-pfn", image=image)
res_vol = modal.Volume.from_name("lcw-results", create_if_missing=True)

ARMS = {"robust": dict(robust=True, k=24, wards=64), "robust, one record at a time": dict(robust=True, k=1, wards=1536),
        "clean": dict(robust=False, k=24, wards=64)}
OPTS = dict(seed=0, lr=1e-3, steps=8000, warmup=200, log_every=500, ckpt_minutes=3.0, d=128, layers=4, heads=4, ff=256)


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=60 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def run_arm(arm: str, run_id: str, steps: int):
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    a = ARMS[arm]
    opts = dict(OPTS, steps=steps, k=a["k"], wards=a["wards"])
    out = f"/results/tod_pfn/{run_id}/{arm.replace(', ', '_').replace(' ', '_')}"
    os.makedirs(out, exist_ok=True)
    res_vol.reload()

    def log(s):
        print(f"[{arm} {time.strftime('%H:%M:%S')}] {s}", flush=True)

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    log(f"training WardPFN in world 2, {'with' if a['robust'] else 'without'} interventions, {a['k']} records per ward")
    model, state = P.train_pfn(a["robust"], opts, "cuda", log, checkpoint, state)
    k_eval = 25 if a["k"] > 1 else 1
    log("testing in 12 wards, 500 records each")
    table = P.evaluate_pfn(model, k_eval, "cuda", 500, 0)
    log("intervention probes")
    probes = P.probe_pfn(model, k_eval if k_eval == 1 else 25, "cuda", 200, 777)
    res = {"arm": arm, "steps": state["step"], "curve": state["curve"], "error_pct": table, "probes": probes}
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    res_vol.commit()
    return res


# ----------------------------------------------------------------------------------------------- Experiment D
# From understanding time to deciding: how many outcomes a decision learner needs to clear the gate, from scratch,
# from the time encoder, or from a decision agent trained on another decision; the time encoder's zero-shot answer
# needs none.

DECISION_STEPS = 4000
EVAL_STEPS = [5, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000]
LEARNER_MINUTES = 5.0           # each learner needs about 2.2 minutes on an L4
SCRATCH, FROM_TIME, FROM_AGENT = "from scratch", "from the time encoder", "from the decision agent"
NO_BREAKS = "from scratch, no breaks"      # outcome-only, trained without any break: the necessity contrast


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


LP_FT = dict(head_only_steps=200, body_lr_scale=0.1)     # the follow-up's fine-tuning recipe, fixed before it ran


def _learner_dir(run_id: str, arm: str, task: str, recipe: str = "", seed: int = 0) -> str:
    return (f"/results/tod_pfn/{run_id}/learners{'_' + recipe if recipe else ''}{f'_s{seed}' if seed else ''}/"
            f"{_slug(arm)}/{_slug(task)}")


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=60 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def train_time_encoder(run_id: str, steps: int):
    """Only when no finished WardPFN run is given: the time encoder, trained on the god clock."""
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    out = f"/results/tod_pfn/{run_id}/time"
    os.makedirs(out, exist_ok=True)
    res_vol.reload()

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    log = lambda m: print(f"[time encoder {time.strftime('%H:%M:%S')}] {m}", flush=True)
    log("training the time encoder (god clock) in world 2")
    _, state = P.train_pfn(True, dict(OPTS, steps=steps, k=24, wards=64), "cuda", log, checkpoint, state)
    return {"steps": state["step"]}


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=20 * 60, cpu=2.0, memory=8192,
              retries=modal.Retries(max_retries=1, initial_delay=10.0, backoff_coefficient=1.0))
def train_learner(arm: str, task: str, run_id: str, steps: int, time_state: str, recipe: str = "", seed: int = 0):
    """One decision learner: trained on the outcomes of `task` only (never the time), across the breaks of world 2,
    starting from scratch, from the time encoder or from the decision agent; the gate is checked at EVAL_STEPS.
    recipe "lp-ft": a pretrained start learns its head alone first, then its body at a tenth of the rate (LP_FT).
    seed: the learner's own seed (its initialisation and the wards it draws); arm NO_BREAKS trains without breaks."""
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    out = _learner_dir(run_id, arm, task, recipe, seed)
    os.makedirs(out, exist_ok=True)
    res_vol.reload()
    init = None
    if arm == FROM_TIME:
        init = torch.load(time_state, weights_only=False)["model"]
    elif arm == FROM_AGENT:
        init = torch.load(f"{_learner_dir(run_id, SCRATCH, P.TRAINED)}/state.pt", weights_only=False)["model"]
    gate = P.gate_records()

    def history(model):
        passed, rows = P.gate_check(model, task, gate, "cuda")
        return {"gate": passed, "kinds": rows}

    def checkpoint(st):
        torch.save(st, f"{out}/state.pt")
        res_vol.commit()

    log = lambda m: print(f"[{arm}{' ' + recipe if recipe else ''}{f' s{seed}' if seed else ''} | {task} "
                          f"{time.strftime('%H:%M:%S')}] {m}", flush=True)
    state = torch.load(f"{out}/state.pt", weights_only=False) if os.path.exists(f"{out}/state.pt") else None
    opts = dict(OPTS, steps=steps, k=24, wards=64, objective="dose", task=task, eval_steps=EVAL_STEPS, seed=seed,
                max_minutes=LEARNER_MINUTES, log_every=1000, **(LP_FT if recipe == "lp-ft" and init is not None else {}))
    _, state = P.train_pfn(arm != NO_BREAKS, opts, "cuda", log, checkpoint, state, init=init, history=history)
    first = next((h["outcomes"] for h in state["history"] if h["gate"]), None)
    log(f"done at step {state['step']}; " + (f"gate first cleared after {first:,} outcomes" if first is not None
                                             else "gate not cleared"))
    res = {"arm": arm, "task": task, "recipe": recipe, "seed": seed, "steps": state["step"], "outcomes_per_step": 64 * 24,
           "history": state["history"], "curve": state["curve"]}
    json.dump(res, open(f"{out}/history.json", "w"), indent=1)
    res_vol.commit()
    return res


@app.function(gpu="L4", volumes={"/results": res_vol}, timeout=20 * 60, cpu=2.0, memory=8192)
def eval_decisions(run_id: str, time_state: str):
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    res_vol.reload()

    def load(path, out):
        m = P.build_model(OPTS["d"], OPTS["layers"], OPTS["heads"], OPTS["ff"], out)
        m.load_state_dict(torch.load(path, weights_only=False)["model"])
        return m.to("cuda").eval()

    time_model = load(time_state, len(w.GRID))
    learners = {}
    for arm in (SCRATCH, FROM_TIME, FROM_AGENT):
        for task in P.TASKS:
            path = f"{_learner_dir(run_id, arm, task)}/state.pt"
            if os.path.exists(path):
                learners.setdefault(arm, {})[task] = load(path, 1)
    print(f"[decisions {time.strftime('%H:%M:%S')}] the time encoder's zero-shot gate, then 12 test wards", flush=True)
    gate = P.gate_records()
    zero = {}
    for task in P.TASKS:
        passed, rows = P.gate_check(time_model, task, gate, "cuda")
        zero[task] = {"gate": passed, "kinds": rows}
    table = P.evaluate_decisions(time_model, learners, 25, "cuda", 500, 0)
    res = {"time_state": time_state, "zero_shot_gate": zero, "error_pct": table}
    json.dump(res, open(f"/results/tod_pfn/{run_id}/decisions.json", "w"), indent=1)
    res_vol.commit()
    return res


@app.function(volumes={"/results": res_vol}, timeout=3 * 60 * 60, cpu=0.125, memory=256)
def decisions(run_id: str, steps: int, time_run: str, time_steps: int):
    """One function owns the whole of Experiment D, so --detach keeps it all alive."""
    from causal_worlds import time_of_day_pfn as P
    res_vol.reload()
    time_state = f"/results/tod_pfn/{time_run}/robust/state.pt" if time_run else ""
    if not time_state or not os.path.exists(time_state):
        print(f"no time encoder at {time_state or '(none given)'}: training a new one first", flush=True)
        train_time_encoder.remote(run_id, time_steps)
        time_state = f"/results/tod_pfn/{run_id}/time/state.pt"
    first = [(SCRATCH, t, run_id, steps, time_state) for t in P.TASKS] + \
            [(FROM_TIME, t, run_id, steps, time_state) for t in P.TASKS]
    histories = list(train_learner.starmap(first, return_exceptions=True))
    agent = next((h for h in histories if isinstance(h, dict) and h["arm"] == SCRATCH and h["task"] == P.TRAINED), None)
    if agent is not None:
        second = [(FROM_AGENT, t, run_id, steps, time_state) for t in P.TASKS if t != P.TRAINED]
        histories += list(train_learner.starmap(second, return_exceptions=True))
    failed = [repr(h) for h in histories if not isinstance(h, dict)]
    return {"histories": [h for h in histories if isinstance(h, dict)], "failed": failed,
            "result": eval_decisions.remote(run_id, time_state)}


@app.function(volumes={"/results": res_vol}, timeout=30 * 60, cpu=2.0, memory=4096)
def probe_learners(run_id: str, time_state: str):
    """The necessity test on the PFN: the nine probes for every learner trained from scratch (outcome-only agents
    that cleared the gate), beside the time encoder and the robust ideal on the same decision. CPU."""
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    res_vol.reload()

    def load(path, out):
        m = P.build_model(OPTS["d"], OPTS["layers"], OPTS["heads"], OPTS["ff"], out)
        m.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
        return m.eval()

    time_model = load(time_state, len(w.GRID))
    out = {}
    for task in P.TASKS:
        print(f"[probes {time.strftime('%H:%M:%S')}] {task}", flush=True)
        scratch = load(f"{_learner_dir(run_id, SCRATCH, task)}/state.pt", 1)
        out[task] = {"learner from scratch": P.probe_task(P.task_decider(scratch, task, 25, "cpu"), task),
                     "time encoder, zero-shot": P.probe_task(P.task_decider(time_model, task, 25, "cpu"), task),
                     "robust ideal": P.probe_task(P.ideal_decider(task), task)}
    json.dump(out, open(f"/results/tod_pfn/{run_id}/probes.json", "w"), indent=1)
    res_vol.commit()
    return out


@app.function(volumes={"/results": res_vol}, timeout=2 * 60 * 60, cpu=0.125, memory=256)
def followup(run_id: str, steps: int, time_run: str):
    """After Experiment D: the pretrained starts again with LP-FT, and the probes of the learners from scratch."""
    from causal_worlds import time_of_day_pfn as P
    res_vol.reload()
    time_state = f"/results/tod_pfn/{time_run}/robust/state.pt"
    if not os.path.exists(f"{_learner_dir(run_id, SCRATCH, P.TRAINED)}/state.pt") or not os.path.exists(time_state):
        return {"error": f"no Experiment D run {run_id} or no time encoder in {time_run}"}
    probes = probe_learners.spawn(run_id, time_state)
    jobs = [(FROM_TIME, t, run_id, steps, time_state, "lp-ft") for t in P.TASKS] + \
           [(FROM_AGENT, t, run_id, steps, time_state, "lp-ft") for t in P.TASKS if t != P.TRAINED]
    new = list(train_learner.starmap(jobs, return_exceptions=True))
    before = []
    for arm in (SCRATCH, FROM_TIME, FROM_AGENT):
        for t in P.TASKS:
            f = f"{_learner_dir(run_id, arm, t)}/history.json"
            if os.path.exists(f):
                before.append(json.load(open(f)))
    return {"histories": before + [h for h in new if isinstance(h, dict)],
            "failed": [repr(h) for h in new if not isinstance(h, dict)], "probes": probes.get()}


SEEDS = (1, 2)


@app.function(volumes={"/results": res_vol}, timeout=30 * 60, cpu=2.0, memory=4096)
def probe_seeds(run_id: str):
    """Probes for every learner from scratch of the extra seeds, and for the learner trained without breaks. CPU."""
    import torch
    from causal_worlds import time_of_day_pfn as P
    from causal_worlds import time_of_day_world as w
    w.set_world(2)
    res_vol.reload()
    out = {}
    for arm, task, seed in [(SCRATCH, t, s) for s in SEEDS for t in P.TASKS] + [(NO_BREAKS, P.TRAINED, 0)]:
        path = f"{_learner_dir(run_id, arm, task, '', seed)}/state.pt"
        if not os.path.exists(path):
            continue
        m = P.build_model(OPTS["d"], OPTS["layers"], OPTS["heads"], OPTS["ff"], 1)
        m.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
        out[f"{arm} s{seed} | {task}"] = P.probe_task(P.task_decider(m.eval(), task, 25, "cpu"), task)
    json.dump(out, open(f"/results/tod_pfn/{run_id}/probes_seeds.json", "w"), indent=1)
    res_vol.commit()
    return out


@app.function(volumes={"/results": res_vol}, timeout=2 * 60 * 60, cpu=0.125, memory=256)
def seeds_run(run_id: str, steps: int, time_run: str):
    """Seeds 1 and 2 for the learners from scratch and from the time encoder (LP-FT), and the learner trained without
    breaks; then their probes. Seed 0 is the Experiment D run itself."""
    from causal_worlds import time_of_day_pfn as P
    res_vol.reload()
    time_state = f"/results/tod_pfn/{time_run}/robust/state.pt"
    if not os.path.exists(f"{_learner_dir(run_id, SCRATCH, P.TRAINED)}/state.pt") or not os.path.exists(time_state):
        return {"error": f"no Experiment D run {run_id} or no time encoder in {time_run}"}
    jobs = [(SCRATCH, t, run_id, steps, time_state, "", s) for s in SEEDS for t in P.TASKS] + \
           [(FROM_TIME, t, run_id, steps, time_state, "lp-ft", s) for s in SEEDS for t in P.TASKS] + \
           [(NO_BREAKS, P.TRAINED, run_id, steps, time_state, "", 0)]
    new = list(train_learner.starmap(jobs, return_exceptions=True))
    before = []
    for arm, recipe in ((SCRATCH, ""), (FROM_TIME, "lp-ft")):
        for t in P.TASKS:
            f = f"{_learner_dir(run_id, arm, t, recipe)}/history.json"
            if os.path.exists(f):
                before.append(json.load(open(f)))
    return {"histories": before + [h for h in new if isinstance(h, dict)],
            "failed": [repr(h) for h in new if not isinstance(h, dict)], "probes": probe_seeds.remote(run_id)}


def _first_good(h):
    ok = [max(m - a for m, a in e["kinds"].values()) <= 3.0 + 1e-9 for e in h]
    first = next((e["outcomes"] for e, k in zip(h, ok) if k), None)
    good = next((h[i]["outcomes"] for i in range(len(h)) if all(ok[i:])), None)
    return first, good


def _print_seeds(r: Dict) -> None:
    import statistics
    from causal_worlds import time_of_day_pfn as P
    H = {}
    for h in r["histories"]:
        H[(h["arm"], h.get("recipe", ""), h["task"], h.get("seed", 0))] = h["history"]
    print("\nOutcomes before the gate was cleared for good, seeds 0, 1, 2 (time encoder starts use LP-FT)")
    print(f"   {'decision':38s} {'from scratch':>26s} {'from the time encoder':>26s} {'median ratio':>13s}")
    for task in P.TASKS:
        cells, med = [], []
        for arm, recipe in ((SCRATCH, ""), (FROM_TIME, "lp-ft")):
            g = [_first_good(H[(arm, recipe, task, s)])[1] if (arm, recipe, task, s) in H else None for s in (0,) + SEEDS]
            cells.append(", ".join(_n(x) if x is not None else "no" for x in g))
            med.append(statistics.median(g) if None not in g else None)      # a seed that never cleared: no ratio
        ratio = f"{med[0] / med[1]:.0f}x" if None not in med else "-"
        print(f"   {task:38s} {cells[0]:>26s} {cells[1]:>26s} {ratio:>13s}")
    gap = lambda e: max(m - a for m, a in e["kinds"].values())
    nb = H.get((NO_BREAKS, "", P.TRAINED, 0))
    if nb:
        print(f"\n{NO_BREAKS}, {P.TRAINED}: worst gap to the doctor who knows the break along training")
        print("   " + "  ".join(f"{_n(e['outcomes'])} {gap(e):+.1f}" for e in nb))
        worst = max(nb[-1]["kinds"].items(), key=lambda kv: kv[1][0] - kv[1][1])
        print(f"   at the end, worst kind: {worst[0]} ({worst[1][0]:.1f} % against {worst[1][1]:.1f} % for the doctor)")
    print("\nProbes: follow rate when a cue or source is moved 3 h (0: ignores it, 1: follows it)")
    show = {"all four clocks (the server)": "server", "clock A alone": "clock A", "sensor 1 (window light)": "window light",
            "sensors 2 and 3 (the body clock)": "body clock"}
    print(f"   {'':62s} " + " ".join(f"{c:>12s}" for c in show.values()))
    for who, v in r["probes"].items():
        print(f"   {who[:62]:62s} " + " ".join(f"{v[p]:12.2f}" for p in show))


def _n(o) -> str:
    return "-" if o is None else (f"{o / 1e6:.1f}M" if o >= 1e6 else f"{o / 1e3:.0f}k" if o >= 1e3 else str(o))


def _print_decisions(r: Dict) -> None:
    from causal_worlds import time_of_day_pfn as P
    hist = {(h["arm"], h["task"]): h["history"] for h in r["histories"]}
    zero = r["result"]["zero_shot_gate"]
    gap = lambda rows: max(m - a for m, a in rows.values())
    def passes(e):                    # recomputed with the tolerance, so runs saved before the fix read the same
        return max(m - a for m, a in e["kinds"].values()) <= 3.0 + 1e-9

    def cleared(h):
        ok = [passes(e) for e in h]
        first = next((e["outcomes"] for e, k in zip(h, ok) if k), None)
        good = next((h[i]["outcomes"] for i in range(len(h)) if all(ok[i:])), None)
        return f"{_n(first)} / {_n(good)}" if first is not None else "not cleared"

    print("\nOutcomes each learner needed before it cleared the gate (on every kind of training break, within 3 points of"
          "\nthe doctor who knows the break): first time / for good. The time encoder reads each schedule off the hour.")
    print(f"   {'decision':38s} {'time encoder':>14s} {SCRATCH:>14s} {FROM_TIME:>22s} {FROM_AGENT:>24s}")
    for task in P.TASKS:
        z = max(m - a for m, a in zero[task]["kinds"].values()) <= 3.0 + 1e-9
        cells = [f"{'0 (cleared)' if z else 'not cleared':>14s}"]
        for arm, width in ((SCRATCH, 14), (FROM_TIME, 22), (FROM_AGENT, 24)):
            h = hist.get((arm, task))
            cells.append(f"{'-' if h is None else cleared(h):>{width}s}")
        print(f"   {task:38s} " + " ".join(cells))
    for task in P.TASKS:
        print(f"\n{task}: worst gap to the doctor who knows the break (points; the gate is 3 or less)")
        print(f"   time encoder, zero-shot: {gap(zero[task]['kinds']):+.1f}")
        for arm in (SCRATCH, FROM_TIME, FROM_AGENT):
            h = hist.get((arm, task))
            if h:
                print(f"   {arm:24s} " + "  ".join(f"{_n(e['outcomes'])} {gap(e['kinds']):+.1f}" for e in h))
    print("\nError (%) in the 12 test wards, 500 records each, at the end of training")
    for ward, row in r["result"]["error_pct"].items():
        print(f"\n{ward}")
        for task, v in row.items():
            print(f"   {task:38s} " + "  ".join(f"{k} {e:5.1f}" for k, e in v.items()))


def _cleared(h) -> str:
    ok = [max(m - a for m, a in e["kinds"].values()) <= 3.0 + 1e-9 for e in h]
    first = next((e["outcomes"] for e, k in zip(h, ok) if k), None)
    good = next((h[i]["outcomes"] for i in range(len(h)) if all(ok[i:])), None)
    return f"{_n(first)} / {_n(good)}" if first is not None else "not cleared"


def _print_followup(r: Dict) -> None:
    from causal_worlds import time_of_day_pfn as P
    hist = {(h["arm"], h.get("recipe", "")): {} for h in r["histories"]}
    for h in r["histories"]:
        hist[(h["arm"], h.get("recipe", ""))][h["task"]] = h["history"]
    cols = [((SCRATCH, ""), "from scratch"), ((FROM_TIME, ""), "time enc."), ((FROM_TIME, "lp-ft"), "time enc. LP-FT"),
            ((FROM_AGENT, ""), "dec. agent"), ((FROM_AGENT, "lp-ft"), "dec. agent LP-FT")]
    print("\nOutcomes before the gate was cleared, first time / for good (LP-FT: head alone for 200 steps, then the"
          "\nbody at a tenth of the learning rate)")
    print(f"   {'decision':38s} " + " ".join(f"{c:>17s}" for _, c in cols))
    for task in P.TASKS:
        print(f"   {task:38s} " + " ".join(f"{(_cleared(hist[k][task]) if task in hist.get(k, {}) else '-'):>17s}"
                                           for k, _ in cols))
    gap = lambda e: max(m - a for m, a in e["kinds"].values())
    for task in P.TASKS:
        print(f"\n{task}: worst gap to the doctor who knows the break (points; the gate is 3 or less)")
        for k, c in cols:
            h = hist.get(k, {}).get(task)
            if h:
                print(f"   {c:17s} " + "  ".join(f"{_n(e['outcomes'])} {gap(e):+.1f}" for e in h))
    print("\nProbes: follow rate when a cue or source is moved 3 h (0: ignores it, 1: follows it)")
    show = {"all four clocks (the server)": "server", "clock A alone": "clock A", "sensor 1 (window light)": "window light",
            "sensors 2 and 3 (the body clock)": "body clock"}
    for task, rows in r["probes"].items():
        print(f"\n{task}")
        print(f"   {'':26s} " + " ".join(f"{c:>13s}" for c in show.values()))
        for who, v in rows.items():
            print(f"   {who:26s} " + " ".join(f"{v[p]:13.2f}" for p in show))


@app.local_entrypoint()
def main(run_id: str = "", steps: int = 8000, decisions_only: bool = False, time_run: str = "",
         learner_steps: int = DECISION_STEPS, followup_only: bool = False, seeds_only: bool = False):
    if seeds_only:
        print(f"seeds 1 and 2 for Experiment D run {run_id}, and the learner trained without breaks; to carry on after "
              f"an interruption, run the same command again")
        r = seeds_run.remote(run_id, learner_steps, time_run)
        if "error" in r:
            print("FAILED", r["error"])
            return
        for f in r["failed"]:
            print("FAILED", f)
        _print_seeds(r)
        print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{run_id}")
        return
    if followup_only:
        print(f"follow-up of Experiment D run {run_id}: pretrained starts with LP-FT, and probes of the learners from "
              f"scratch; to carry on after an interruption, run the same command again")
        r = followup.remote(run_id, learner_steps, time_run)
        if "error" in r:
            print("FAILED", r["error"])
            return
        for f in r["failed"]:
            print("FAILED", f)
        _print_followup(r)
        print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{run_id}")
        return
    if decisions_only:
        rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-tod-decisions"
        print(f"run {rid}: Experiment D (from understanding time to deciding), world 2; results in tod_pfn/{rid}/")
        print(f"to carry on after an interruption: modal run --detach modal_tod_pfn.py --decisions-only --run-id {rid}"
              + (f" --time-run {time_run}" if time_run else ""))
        r = decisions.remote(rid, learner_steps, time_run, steps)
        for f in r["failed"]:
            print("FAILED", f)
        _print_decisions(r)
        print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{rid}")
        return
    _main_arms(run_id, steps)


def _main_arms(run_id: str = "", steps: int = 8000):
    rid = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "-tod-pfn"
    print(f"run {rid}: WardPFN, world 2, arms {list(ARMS)}; results in volume lcw-results under tod_pfn/{rid}/")
    print(f"to carry on after an interruption: modal run --detach modal_tod_pfn.py --run-id {rid}")
    outs = list(run_arm.starmap([(a, rid, steps) for a in ARMS], return_exceptions=True))
    for o in outs:
        if not isinstance(o, dict):
            print("FAILED", repr(o))
            continue
        print(f"\n{o['arm']}: {o['steps']} steps")
        for ward, r in o["error_pct"].items():
            print(f"   {ward:45s} PFN {r['pfn']:5.1f}%  | vote {r['majority vote']:5.1f}  EHR rule {r['trust the EHR']:5.1f}")
        print("   follow rate at +-3 h: " + ", ".join(f"{p} {v:.2f}" for p, v in o["probes"].items()))
    print(f"\nfetch everything with: modal volume get lcw-results tod_pfn/{rid}")
