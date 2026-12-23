"""
WardPFN: a prior-fitted network for the time-of-day world (time_of_day_world.py), the PFN arm of the experiment.

It is trained on the true time: in the time domain a trusted reference clock exists, so
synthetic records can be labelled with the true time, and the broken clocks are the interventions. It reads a whole
ward at once: K records of different patients from the same ward, which share the ward's mechanism (the same server
offset, the same frozen clock, the same blocked window). Every record attends to every other record of its ward, so
the network can infer the ward's intervention in context, from unlabelled records, before reading the time of each.

For each record it outputs a distribution over the 288 five-minute slots of the day; the dose decision is "give it"
when the probability of being inside a dose window is above one half.

Arms: robust (training wards drawn from the training family of interventions), clean (no intervention ever), and
robust read one record at a time (K = 1: no ward context).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional

import numpy as np

from . import time_of_day_world as w

IN_WIN = w.in_window(w.GRID).astype(np.float32)          # (288,) which slots are inside a dose window
RICH = False         # Appendix E only: the network is also told the interventions, plus a present flag for every cue
DOMAIN_DIM = None    # Appendix E only: width of that input (ward_recovery.told_family.DIM)


def features(x: Dict[str, np.ndarray]) -> np.ndarray:
    """(n, F) features of n records: sin and cos of every clock reading, the window light (0 if not recorded) and a
    flag saying whether it was, cortisol and temperature. With RICH (Appendix E): masked readings are 0, with a present
    flag for each clock, cortisol and temperature, and the told interventions at the end."""
    a = 2 * np.pi * x["clocks"] / 24.0
    n = len(a)
    light = x["light"]
    present = (~np.isnan(light)).all(1, keepdims=True).astype(np.float32)
    parts = [np.nan_to_num(np.sin(a), nan=0.0).reshape(n, -1), np.nan_to_num(np.cos(a), nan=0.0).reshape(n, -1),
             np.nan_to_num(light, nan=0.0), present, np.nan_to_num(x["cort"], nan=0.0),
             np.nan_to_num(x["temp"], nan=0.0)]
    if RICH:
        default = np.zeros((n, DOMAIN_DIM), np.float32)
        parts += [(~np.isnan(x["clocks"])).all(1).astype(np.float32),
                  (~np.isnan(x["cort"])).all(1, keepdims=True).astype(np.float32),
                  (~np.isnan(x["temp"])).all(1, keepdims=True).astype(np.float32),
                  x.get("domain", default)]
    return np.concatenate(parts, 1).astype(np.float32)


def n_features() -> int:
    base = w.R * 4 * 2 + w.R + 1 + 2 * w.R
    if RICH:
        return base + 4 + 2 + DOMAIN_DIM
    return base


def draw_wards(n_wards: int, k: int, robust: bool, rng: np.random.Generator, family: str = "sources",
               return_raw: bool = False):
    """n_wards wards of k records each, each ward with its own intervention from the training family (robust) or
    none (clean). Returns features (n_wards, k, F) and the true times (n_wards, k).
    family "independent": robust wards draw their faults cue by cue instead (w.sample_independent), the control for
    learning shared sources. return_raw: also return the raw readings of all n_wards * k records, as one dict."""
    X, T, raw = [], [], []
    for _ in range(n_wards):
        if robust and family in ("told_mix", "told_mix_readout", "told_mix_rich", "told_mix_focus", "told_mix_focus3"):
            from .ward_recovery import mix_family as MF                 # one-record wards; 8 records share each draw of the family
            per = 16 if n_wards >= 1024 else 8
            sampler = {"told_mix_readout": MF.sample_readout, "told_mix_rich": MF.sample_rich,
                       "told_mix_focus": MF.sample_focus, "told_mix_focus3": MF.sample_focus3}.get(family, MF.sample_mix)
            x = sampler(max(1, n_wards // per), per, rng)
            if return_raw:
                return features(x)[:, None], x["T"][:, None], x
            return features(x)[:, None], x["T"][:, None]
        elif robust and family in ("told", "told_focus") and k == 1:
            from .ward_recovery import told_family as TF            # wards of one record: draw them all at once
            x = TF.sample_singles(n_wards, rng, focus=family == "told_focus")
            if return_raw:
                return features(x)[:, None], x["T"][:, None], x
            return features(x)[:, None], x["T"][:, None]
        elif robust and family in ("told", "told_focus"):
            from .ward_recovery import told_family as TF
            x = TF.sample_ward(k, rng, focus=family == "told_focus")
        elif robust and family == "independent":
            x = (w.sample_independent3 if w.WORLD == 3 else w.sample_independent)(k, rng)
        else:
            x = w.sample(k, w.draw_training_regime(rng, robust), rng)
        X.append(features(x))
        T.append(x["T"])
        if return_raw:
            raw.append(x)
    if return_raw:
        return np.stack(X), np.stack(T), {key: np.concatenate([r[key] for r in raw]) for key in raw[0]}
    return np.stack(X), np.stack(T)


def vote_time_torch(x: Dict[str, np.ndarray], device: str):
    """w.vote_time on the GPU (the same rule, in float64): the time most cues agree with. Used as the training target
    of the control encoder that learns the cues' consensus instead of the hidden time."""
    import torch
    f = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
    circ = lambda v: torch.remainder(v + 12.0, 24.0) - 12.0
    tg = f(w._TG)                                                                    # (1, G, R)
    votes = (circ(f(x["clocks"])[:, None] - tg[..., None]).abs() < 0.5).sum((-1, -2)).double()
    if not np.isnan(x["light"]).all():
        votes += ((f(x["light"])[:, None] - f(w.sun(w._TG))).abs() < 0.15).sum(-1)
    votes += ((f(x["cort"])[:, None] - f(w.cortisol(w._TG))).abs() < 0.3).sum(-1)
    votes += ((f(x["temp"])[:, None] - f(w.temperature(w._TG))).abs() < 0.3).sum(-1)
    best = (votes == votes.max(1, keepdim=True).values).double()
    ang = 2 * np.pi * f(w.GRID) / 24.0
    return torch.remainder(torch.atan2((best * torch.sin(ang)).sum(1), (best * torch.cos(ang)).sum(1)) * 24.0
                           / (2 * np.pi), 24.0)


def build_model(d: int = 128, layers: int = 4, heads: int = 4, ff: int = 256, out: int = 288):
    import torch
    import torch.nn as nn

    class WardPFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(n_features(), d), nn.GELU(), nn.Linear(d, d))
            layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.backbone = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(d + n_features(), 2 * d), nn.GELU(), nn.Linear(2 * d, out))

        def represent(self, x):                    # (B, K, F) -> each record's representation in its ward, (B, K, d)
            return self.norm(self.backbone(self.enc(x)))

        def forward(self, x):                      # -> (B, K, out): 288 slot logits (time) or 1 dose logit
            return self.head(torch.cat([self.represent(x), x], -1))

    return WardPFN()


def p_dose(model, X: np.ndarray, device: str, batch: int = 256) -> np.ndarray:
    """Probability of being inside a dose window, for wards X (B, K, F) -> (B, K)."""
    import torch
    out = []
    win = torch.tensor(IN_WIN, device=device)
    model.eval()
    with torch.no_grad():
        for b0 in range(0, len(X), batch):
            lg = model(torch.tensor(X[b0:b0 + batch], device=device))
            out.append((torch.softmax(lg.float(), -1) @ win).cpu().numpy())
    return np.concatenate(out)


def decide_records(model, k: int, device: str) -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """A decision rule over n records of one ward (n a multiple of k): they are read in wards of k consecutive
    records."""
    def decide(x):
        F_ = features(x)
        n = len(F_)
        p = p_dose(model, F_.reshape(n // k, k, -1), device).reshape(n)
        return p > 0.5
    return decide


def train_pfn(robust: bool, opts: Dict, device: str, log: Callable[[str], None],
              checkpoint: Optional[Callable[[Dict], None]] = None, state: Optional[Dict] = None,
              init: Optional[Dict] = None, history: Optional[Callable] = None):
    """Trains on freshly drawn wards every step (seeded by (seed, step), so a resumed run draws the same wards).
    objective "time": cross-entropy on the slot of the true time (the simulator's hidden clock). objective "dose": a decision
    learner, trained on the outcome of opts["task"] alone (by default the dose schedule), never on the time.

    init: the weights of a trained WardPFN to start from; its encoder and backbone are kept, its head is new.
    Fine-tuning recipe (LP-FT, Kumar et al. 2022): for the first opts["head_only_steps"] steps only the head learns;
    after that the body (encoder, backbone, norm) learns at opts["body_lr_scale"] times the learning rate.
    history(model) -> dict is called before the first step and after every step in opts["eval_steps"]; each result
    is kept in state["history"] with the step and the number of outcomes seen. Training stops at opts["steps"] or
    after opts["max_minutes"]. Returns (model, state).
    Controls: opts["family"] = "independent" draws faults cue by cue (w.sample_independent);
    opts["target"] = "vote" trains a time reader on the cues' consensus (the majority vote's time) instead of the
    hidden time, with the same number of labelled records."""
    import torch
    torch.manual_seed(opts["seed"])
    dose = opts.get("objective", "time") == "dose"
    task = opts.get("task", TRAINED)
    model = build_model(opts.get("d", 128), opts.get("layers", 4), opts.get("heads", 4), opts.get("ff", 256),
                        1 if dose else len(w.GRID)).to(device)
    if init is not None:
        model.load_state_dict({n: v for n, v in init.items() if not n.startswith("head.")}, strict=False)
    head_only, body_scale = opts.get("head_only_steps", 0), opts.get("body_lr_scale", 1.0)
    if head_only or body_scale != 1.0:
        head = [q for n, q in model.named_parameters() if n.startswith("head.")]
        body = [q for n, q in model.named_parameters() if not n.startswith("head.")]
        opt = torch.optim.AdamW([{"params": body, "body": True}, {"params": head, "body": False}],
                                lr=opts["lr"], weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=0.0)
    state = state or {"step": 0, "curve": []}
    state.setdefault("history", [])
    if "model" in state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        log(f"  resumed at step {state['step']}")
    steps, k, B = opts["steps"], opts["k"], opts["wards"]
    eval_steps = set(opts.get("eval_steps", ()))

    def record():
        state["history"].append(dict(step=state["step"], outcomes=state["step"] * B * k, **history(model)))
        model.train()

    if history is not None and not state["history"]:
        record()
    # minutes already spent before a resume count against max_minutes, so a retried run cannot spend the cap twice
    t0, t_ck = time.time() - 60 * state.get("minutes", 0.0), time.time()
    model.train()
    while state["step"] < steps:
        if opts.get("max_minutes") and time.time() - t0 > 60 * opts["max_minutes"]:
            log(f"  stopped at step {state['step']}: the {opts['max_minutes']}-minute limit")
            break
        step = state["step"]
        rng = np.random.default_rng([opts["seed"], step])
        if opts.get("target", "time") == "vote":       # control: learn the cues' consensus, not the hidden time
            X, _, raw = draw_wards(B, k, robust, rng, opts.get("family", "sources"), return_raw=True)
            # + 1e-6: the vote's time often sits exactly on a slot boundary, where floor() would depend on rounding
            T = (vote_time_torch(raw, device).cpu().numpy().reshape(B, k) + 1e-6) % 24.0
        else:
            X, T = draw_wards(B, k, robust, rng, opts.get("family", "sources"))
        y = torch.tensor((np.floor(T * 12).astype(int)) % len(w.GRID), device=device)
        target = TASKS[task](T) if dose else w.in_window(T)
        yd = torch.tensor(target.astype(np.float32), device=device)
        prog = step / steps
        if opts.get("time_schedule") and opts.get("max_minutes"):   # a run cut short by its time cap still anneals
            prog = max(prog, (time.time() - t0) / (60 * opts["max_minutes"]))
        lr = opts["lr"] * min(1.0, (step + 1) / opts.get("warmup", 200)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))
        for g in opt.param_groups:
            g["lr"] = lr * ((0.0 if step < head_only else body_scale) if g.get("body") else 1.0)
        logits = model(torch.tensor(X, device=device))
        if dose:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[..., 0], yd)
        else:
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state["step"] = step + 1
        if state["step"] % opts.get("log_every", 500) == 0 or state["step"] == 1:
            with torch.no_grad():
                p_in = (torch.sigmoid(logits[..., 0].float()) if dose else
                        torch.softmax(logits.float(), -1) @ torch.tensor(IN_WIN, device=device)).cpu().numpy()
            acc = float(np.mean((p_in > 0.5) == target))
            state["curve"].append([state["step"], loss.item(), acc])
            log(f"  step {state['step']}/{steps}  loss {loss.item():.3f}  {'decision' if dose else 'dose'} accuracy "
                f"{acc:.3f}  ({(time.time() - t0) / 60:.1f} min)")
        if history is not None and state["step"] in eval_steps:
            record()
        if checkpoint is not None and (time.time() - t_ck > 60 * opts.get("ckpt_minutes", 3) or state["step"] == steps):
            state["model"], state["opt"], state["minutes"] = model.state_dict(), opt.state_dict(), (time.time() - t0) / 60
            checkpoint(state)
            t_ck = time.time()
    if checkpoint is not None and state["step"] < steps:
        state["model"], state["opt"], state["minutes"] = model.state_dict(), opt.state_dict(), (time.time() - t0) / 60
        checkpoint(state)
    model.eval()
    return model, state


def evaluate_pfn(model, k: int, device: str, n: int = 500, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Error (%) in every test ward, on the same records as w.error_table(n, seed), read in wards of k records; the
    majority vote and the EHR rule on the same records."""
    rng = np.random.default_rng(seed)
    out = {}
    decide = decide_records(model, k, device)
    for reg in w.TEST_REGIMES:
        x = w.sample(n, reg, rng)
        truth = w.in_window(x["T"])
        out[reg.name] = {"pfn": 100.0 * float(np.mean(decide(x) != truth)),
                         "majority vote": 100.0 * float(np.mean(w.majority_vote(x) != truth)),
                         "trust the EHR": 100.0 * float(np.mean(w.trust_ehr(x) != truth))}
    return out


def probe_pfn(model, k: int, device: str, n: int = 200, seed: int = 777) -> Dict[str, float]:
    """Follow rates at +-3 h for the nine probes; the intervention moves the cue in every record of the ward."""
    from .interventions import PROBES, follow_rates
    x = w.sample(n, w.TEST_REGIMES[0], np.random.default_rng(seed))
    decide = decide_records(model, k, device)
    return {p: float(np.nanmean([follow_rates(decide, x, p)[d] for d in ("-3", "+3")])) for p in PROBES}


# ----------------------------------------------------------------------------------------------- Experiment D
# From understanding time to deciding. Every decision here is a known function of the hour (its schedule); what is
# uncertain is the hour. A time encoder (trained on the true time to read the hour) answers any such decision with
# no outcomes at all, by reading the schedule off its distribution over the hour. A decision learner never sees the
# hour, only one decision's outcomes, and learns from them: from scratch, from the time encoder's weights, or from
# the weights of a decision agent trained on another decision. The question is how many outcomes each needs before
# it clears the behavioural gate of Richens & Everitt, so the training history is the result.


def _windows(t, centres, half):
    return (np.abs(w.circ(np.asarray(t, float)[..., None] - np.asarray(centres, float))) <= half).any(-1)


TRAINED = "doses 08:00, 17:00, 21:00 (45 min)"
TASKS = {TRAINED: lambda t: w.in_window(t),
         "doses 06:00, 14:00, 22:00 (30 min)": lambda t: _windows(t, [6.0, 14.0, 22.0], 0.5),
         "night shift (22:00 to 06:00)": lambda t: _windows(t, [2.0], 4.0),
         "meals 07:30, 12:30, 18:30 (1 h)": lambda t: _windows(t, [7.5, 12.5, 18.5], 1.0)}


def reads_time(model) -> bool:
    return model.head[-1].out_features == len(w.GRID)


def p_task(model, X: np.ndarray, task: str, device: str, batch: int = 256) -> np.ndarray:
    """Probability that `task` says yes, for wards X (B, K, F) -> (B * K,). A time model reads the task's schedule
    off its distribution over the hour; a decision learner answers the one task it was trained on."""
    import torch
    win = torch.tensor(TASKS[task](w.GRID).astype(np.float32), device=device)
    out = []
    model.eval()
    with torch.no_grad():
        for b0 in range(0, len(X), batch):
            lg = model(torch.tensor(X[b0:b0 + batch], device=device)).float()
            out.append((torch.softmax(lg, -1) @ win if reads_time(model) else torch.sigmoid(lg[..., 0])).cpu().numpy())
    return np.concatenate(out).reshape(-1)


def gate_records(k: int = 25, n_per_kind: int = 200, seed: int = 4242) -> Dict:
    """The behavioural gate of Section 2.4, for a reader of wards: for each kind of training break,
    n_per_kind records in wards of k, each ward with its own break of that kind (size and sign drawn as in
    training), the same records at every check; and, for every task, the error (%) of the reader who knows each
    ward's break, reading the task's schedule off its posterior over the hour."""
    rng = np.random.default_rng(seed)
    gate = {}
    for kind, _ in w.train_family():
        X, T, post = [], [], []
        for _ in range(max(1, n_per_kind // k)):
            reg = w.regime_of_kind(rng, kind)
            x = w.sample(k, reg, rng)
            X.append(features(x))
            T.append(x["T"])
            post.append(w.bayes_aware(x, reg, post=True))
        T, post = np.concatenate(T), np.concatenate(post)
        gate[kind] = {"X": np.stack(X), "T": T,
                      "aware": {task: 100.0 * float(np.mean((post @ f(w.GRID).astype(float) > 0.5) != f(T)))
                                for task, f in TASKS.items()}}
    return gate


def gate_check(model, task: str, gate: Dict, device: str, margin: float = 3.0):
    """Richens & Everitt's condition on the gate records: on every kind of training break the model's error on
    `task` is within `margin` points of the reader who knows the break. Returns (passed, {kind: [model, reader]})."""
    rows = {}
    for kind, g in gate.items():
        wrong = (p_task(model, g["X"], task, device) > 0.5) != TASKS[task](g["T"])
        rows[kind] = [100.0 * float(np.mean(wrong)), g["aware"][task]]
    return all(m - a <= margin + 1e-9 for m, a in rows.values()), rows      # 1e-9: a gap of exactly `margin` passes


def evaluate_decisions(time_model, learners: Dict[str, Dict[str, object]], k: int, device: str, n: int = 500,
                       seed: int = 0) -> Dict:
    """Error (%) for every task in every test ward (the same records as w.error_table(n, seed), read in wards of k):
    the time encoder zero-shot, every learner on the task it was trained on (learners[arm][task]), and the time the
    majority vote reads, put through each task's schedule."""
    rng = np.random.default_rng(seed)
    out = {}
    for reg in w.TEST_REGIMES:
        x = w.sample(n, reg, rng)
        X = features(x).reshape(n // k, k, -1)
        tv = w.vote_time(x)
        row = {}
        for task, f in TASKS.items():
            truth = f(x["T"])
            r = {"time encoder, zero-shot": 100.0 * float(np.mean((p_task(time_model, X, task, device) > 0.5) != truth))}
            for arm, models in learners.items():
                if task in models:
                    r[arm] = 100.0 * float(np.mean((p_task(models[task], X, task, device) > 0.5) != truth))
            r["majority vote"] = 100.0 * float(np.mean(f(tv) != truth))
            row[task] = r
        out[reg.name] = row
    return out


def task_decider(model, task: str, k: int, device: str) -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """A decision rule for `task` over n records (n a multiple of k), read in wards of k consecutive records."""
    def decide(x):
        F_ = features(x)
        n = len(F_)
        return p_task(model, F_.reshape(n // k, k, -1), task, device) > 0.5
    return decide


def ideal_decider(task: str) -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """The robust ideal reader (not told the break; jet lag in its family), reading `task`'s schedule off its posterior."""
    f = TASKS[task]
    return lambda x: w.bayes_mixture(x, True, jet_lag=True, post=True) @ f(w.GRID).astype(float) > 0.5


def probe_task(decide, task: str, n: int = 200, seed: int = 777) -> Dict[str, float]:
    """The nine probes for any decision: among records the rule answers correctly, and where the
    true and the moved time call for different answers of `task`, the share whose answer follows a cue or source
    moved 3 h either way (in every record of the ward). 0: it ignores the cue; 1: it follows it completely."""
    from .interventions import PROBES, intervene
    f = TASKS[task]
    x = w.sample(n, w.TEST_REGIMES[0], np.random.default_rng(seed))
    true = f(x["T"])
    right = decide(x) == true
    out = {}
    for probe, (what, idx) in PROBES.items():
        rates = []
        for d in (-3.0, 3.0):
            moved = f(x["T"] + d)
            m = (moved != true) & right
            if m.any():
                rates.append(float(np.mean(decide(intervene(x, what, idx, d))[m] == moved[m])))
        out[probe] = float(np.mean(rates)) if rates else float("nan")
    return out
