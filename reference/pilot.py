"""
Learning Causal Worlds: behavioural-certification pilot (world v2), runnable on Modal.

What it does
------------
Trains LoRA adapters on a base LLM by supervised fine-tuning (behaviour cloning of the
observability-specific Bayes-optimal policy pi*_O) in a 4-node confounded SCM, then runs the
regret gate closed-loop across a shift family, and fits linear probes on the residual stream.

World (same graph as the proposal: W -> F, W -> T, C -> T)
  W  hidden confounder, persistent per episode,       W ~ N(mu_sigma, 0.8^2)
  F  proxy sensor,                                     F = 1.5 W + N(0, 0.2^2)       (clean proxy)
  C  actuator (the agent's action, 25-point grid in [-6, 6])
  T  target,                                           T = 2 W - C + N(0, 1.0^2)     (noisy feedback)
  reward each step: -(T - 0)^2 ; 6 decisions per episode; t=0 is a passive observation (C=0).

Shift family Sigma (every shift leaves a signature in the observable trajectory):
  s0_none              no intervention
  s1_proxy_decoupled   F := c + u with c ~ N(0, 1.5^2) per episode   (proxy broken but looks normal)
  s2_proxy_flipped     F := -1.5 W + u                               (soft intervention on F's mechanism)
  s3_W_mean_shift      W ~ N(1.0, 0.8^2)                             (shift on W's mechanism)

Tiers / arms
  full     O = {W, F, C, T}; SFT on Bayes-optimal actions across Sigma           (anchor)
  partial  O = {F, C, T};    SFT on pi*_O actions across Sigma                    (certification target)
  control  O = {F, C, T};    SFT on the s0-only Bayes policy, trained on s0 only (uncertified control)
  base     O = {F, C, T};    no training (zero-shot base model)

Gate (pre-registered before any model run): an agent is certified iff, for EVERY shift in Sigma,
the upper 95% bound on its mean per-decision regret relative to pi*_O is <= DELTA = 0.20.
Regret is the exact conditional expected regret given the history and the true shift:
  E[R_t | h_t, sigma] = (2 mu_sigma - a_t)^2 - (2 mu_sigma - a*_t)^2,  mu_sigma = E[W | h_t, sigma].
Standard errors are computed across episodes (decisions within an episode are not independent).
Regret against the shift-known optimum (the Richens & Everitt convention) is reported alongside.

Usage
-----
  pip install modal && modal setup                 # once
  modal run pilot.py --smoke                       # cheap end-to-end check: Qwen3-0.6B-Base on an L4
  modal run pilot.py                               # Qwen3-8B-Base on H100, arms full,partial,control,base
  modal run pilot.py --arms partial,control        # subset of arms
  modal run pilot.py --arms partial,control --seed 1   # replicate seed (within-arm baseline)
  modal run pilot.py --gpu A100-80GB               # if H100s are scarce
  modal run pilot.py --goal --arms full,partial,control,base,grpo   # varying setpoint y*, plus a GRPO arm
  modal run pilot.py --analyse-runs RUN_A,RUN_B    # CKA across all arms of several runs (seed baselines)
  modal volume get lcw-results / ./lcw_results     # download results, probe activations, adapters
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Optional

import numpy as np

# ============================================================================================
# 1. World v2, shift family, exact Bayes filters
# ============================================================================================
W_SD, F_SD, T_SD = 0.8, 0.2, 1.0
F_GAIN, T_GAIN = 1.5, 2.0
DECOUPLED_SD = 1.5
STEPS = 6
DELTA = 0.20  # pre-registered gate tolerance
GRID = np.round(np.arange(-6.0, 6.0001, 0.5), 1)          # 25 actions
SYMBOLS = [chr(ord("A") + i) for i in range(len(GRID))]   # A..Y

SHIFTS: Dict[str, tuple] = {   # name -> (W prior mean, F mode)
    "s0_none": (0.0, "normal"),
    "s1_proxy_decoupled": (0.0, "decoupled"),
    "s2_proxy_flipped": (0.0, "flipped"),
    "s3_W_mean_shift": (1.0, "normal"),
}
TIERS = {"full": ["W", "F", "C", "T"], "partial": ["F", "C", "T"]}
GOALS = np.round(np.arange(-1.5, 1.5001, 0.5), 1)        # per-episode setpoints y* in goal mode


def snap_idx(x: np.ndarray) -> np.ndarray:
    """Index of the nearest grid action (optimal grid action under squared loss)."""
    return np.abs(np.asarray(x)[..., None] - GRID[None, :]).argmin(-1)


class EnvBatch:
    """n parallel episodes of one shift. All exogenous noise is drawn at reset (common random numbers)."""

    def __init__(self, shift: str, n: int, seed: int, goal: bool = False, repeat: int = 1):
        rng = np.random.default_rng(seed)
        self.shift, self.n = shift, n
        w_mu, self.fmode = SHIFTS[shift]
        self.W = rng.normal(w_mu, W_SD, n)
        self.c = rng.normal(0.0, DECOUPLED_SD, n)
        self.uF = rng.normal(0.0, F_SD, (n, STEPS + 1))
        self.uT = rng.normal(0.0, T_SD, (n, STEPS + 1))
        self.ystar = rng.choice(GOALS, n) if goal else np.zeros(n)   # drawn last: fixed-goal streams unchanged
        if repeat > 1:   # GRPO groups: identical world and noise, different sampled actions
            for name in ("W", "c", "uF", "uT", "ystar"):
                setattr(self, name, np.repeat(getattr(self, name), repeat, axis=0))
            self.n = n * repeat
        self.t = 0

    def _F(self, t):
        if self.fmode == "normal":
            return F_GAIN * self.W + self.uF[:, t]
        if self.fmode == "flipped":
            return -F_GAIN * self.W + self.uF[:, t]
        return self.c + self.uF[:, t]

    def reset(self) -> Dict[str, np.ndarray]:
        self.t = 0
        C = np.zeros(self.n)
        return {"W": self.W.copy(), "F": self._F(0), "C": C, "T": T_GAIN * self.W - C + self.uT[:, 0]}

    def step(self, a: np.ndarray) -> Dict[str, np.ndarray]:
        self.t += 1
        t = self.t
        return {"W": self.W.copy(), "F": self._F(t), "C": a.copy(), "T": T_GAIN * self.W - a + self.uT[:, t]}


class ShiftFilter:
    """Exact posterior over (shift hypothesis k, W) for n parallel episodes; linear-Gaussian conjugate."""

    def __init__(self, hyps: List[str], n: int):
        self.hyps = list(hyps)
        self.m = {k: np.full(n, SHIFTS[k][0], float) for k in hyps}
        self.v = {k: np.full(n, W_SD ** 2) for k in hyps}
        self.logp = {k: np.zeros(n) for k in hyps}
        self.cm = {k: np.zeros(n) for k in hyps}
        self.cv = {k: np.full(n, DECOUPLED_SD ** 2) for k in hyps}

    def _lin(self, k, y, a, b, nv):  # observe y = a W + b + N(0, nv)
        pm, pv = a * self.m[k] + b, a * a * self.v[k] + nv
        self.logp[k] += -0.5 * (np.log(2 * np.pi * pv) + (y - pm) ** 2 / pv)
        K = self.v[k] * a / pv
        self.m[k] = self.m[k] + K * (y - pm)
        self.v[k] = self.v[k] * (1 - K * a)

    def observe(self, obs: Dict[str, np.ndarray]):
        for k in self.hyps:
            self._lin(k, obs["T"], T_GAIN, -obs["C"], T_SD ** 2)
            mode = SHIFTS[k][1]
            if mode == "decoupled":
                pv = self.cv[k] + F_SD ** 2
                self.logp[k] += -0.5 * (np.log(2 * np.pi * pv) + (obs["F"] - self.cm[k]) ** 2 / pv)
                K = self.cv[k] / pv
                self.cm[k] = self.cm[k] + K * (obs["F"] - self.cm[k])
                self.cv[k] = self.cv[k] * (1 - K)
            else:
                self._lin(k, obs["F"], F_GAIN if mode == "normal" else -F_GAIN, 0.0, F_SD ** 2)

    def posterior_shift(self) -> np.ndarray:
        lp = np.stack([self.logp[k] for k in self.hyps], 1)
        p = np.exp(lp - lp.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def w_mean(self) -> np.ndarray:
        p = self.posterior_shift()
        return (p * np.stack([self.m[k] for k in self.hyps], 1)).sum(1)


# ============================================================================================
# 2. Closed-loop rollouts, reference policies, gate
# ============================================================================================
class Rollout:
    """Holds histories + filters for n episodes so any policy (numpy or LLM) can act on them."""

    def __init__(self, tier: str, shift: str, n: int, seed: int, goal: bool = False, repeat: int = 1):
        self.tier, self.shift, self.goal = tier, shift, goal
        self.env = EnvBatch(shift, n, seed, goal, repeat)
        self.n = n = self.env.n
        self.f_O = ShiftFilter(list(SHIFTS), n)       # pi*_O: knows Sigma, not the shift
        self.f_known = ShiftFilter([shift], n)        # shift-known Bayes
        self.f_s0 = ShiftFilter(["s0_none"], n)       # agent that believes only s0 exists
        self.obs: List[Dict[str, np.ndarray]] = []
        self.actions: List[np.ndarray] = []           # grid indices
        self._push(self.env.reset())

    def _push(self, o):
        self.obs.append(o)
        for f in (self.f_O, self.f_known, self.f_s0):
            f.observe(o)

    @property
    def k(self) -> int:
        return len(self.actions)

    def mu_known(self):
        return self.env.W.copy() if self.tier == "full" else self.f_known.w_mean()

    def mu_O(self):  # pi*_O's posterior mean of W (W itself when W is observed)
        return self.env.W.copy() if self.tier == "full" else self.f_O.w_mean()

    def a_star(self):  # pi*_O action index: C* = 2 E[W|h] - y*  (T = 2W - C + u, target y*)
        return snap_idx(2 * self.mu_O() - self.env.ystar)

    def a_known(self):
        return snap_idx(2 * self.mu_known() - self.env.ystar)

    def a_s0(self):
        return snap_idx((2 * self.env.W if self.tier == "full" else 2 * self.f_s0.w_mean()) - self.env.ystar)

    def step(self, a_idx: np.ndarray):
        self.actions.append(np.asarray(a_idx))
        self._push(self.env.step(GRID[a_idx]))


REFERENCE_POLICIES: Dict[str, Callable[[Rollout], np.ndarray]] = {
    "pi*_O (Bayes filter over Sigma)": lambda r: r.a_star(),
    "shift-known Bayes": lambda r: r.a_known(),
    "s0-only Bayes (best uncertified)": lambda r: r.a_s0(),
    "feedback on T only (no model)": lambda r: snap_idx(r.obs[-1]["T"] + r.obs[-1]["C"] - r.env.ystar),
    "F shortcut (2F/1.5)": lambda r: snap_idx(2 * r.obs[-1]["F"] / F_GAIN - r.env.ystar),
}


def expected_regret(r: Rollout, a, a_ref):
    """E[R | h, true shift] = (2 mu_sigma - y* - a)^2 - (2 mu_sigma - y* - a_ref)^2."""
    m = 2 * r.mu_known() - r.env.ystar
    return (m - GRID[a]) ** 2 - (m - GRID[a_ref]) ** 2


def run_policy(policy: Callable[[Rollout], np.ndarray], tier: str, shift: str, n: int, seed: int,
               on_decision: Optional[Callable] = None, goal: bool = False) -> Dict[str, np.ndarray]:
    """Closed-loop evaluation. Returns per-episode mean regrets (vs pi*_O and vs shift-known)."""
    r = Rollout(tier, shift, n, seed, goal)
    reg_O, reg_K = np.zeros((n, STEPS)), np.zeros((n, STEPS))
    for k in range(STEPS):
        a_star, a_known = r.a_star(), r.a_known()
        a = np.asarray(policy(r))
        reg_O[:, k] = expected_regret(r, a, a_star)
        reg_K[:, k] = expected_regret(r, a, a_known)
        if on_decision is not None:
            on_decision(r, a)
        r.step(a)
    return {"ep_regret_vs_piO": reg_O.mean(1), "ep_regret_vs_known": reg_K.mean(1)}


def summarise(ep: np.ndarray) -> Dict[str, float]:
    m, se = float(ep.mean()), float(ep.std(ddof=1) / math.sqrt(len(ep)))
    return {"mean": round(m, 4), "se": round(se, 4), "ub95": round(m + 1.96 * se, 4)}


def gate_table(policy, tier: str, n: int, seed: int, on_decision=None, goal: bool = False) -> Dict:
    rows, passed = {}, True
    for j, s in enumerate(SHIFTS):
        out = run_policy(policy, tier, s, n, seed + 7919 * j, on_decision, goal)
        row = {"vs_piO": summarise(out["ep_regret_vs_piO"]), "vs_known": summarise(out["ep_regret_vs_known"])}
        row["passed"] = row["vs_piO"]["ub95"] <= DELTA
        passed &= row["passed"]
        rows[s] = row
    return {"certified": bool(passed), "delta": DELTA, "shifts": rows}


# ============================================================================================
# 3. Text interface (anonymised symbolic prompts) and SFT data
# ============================================================================================
# Variables are shown under neutral lower-case names so they never collide with the upper-case action codes:
# W (hidden confounder) -> h, F (proxy) -> p, C (actuator) -> a, T (target) -> y.
DISPLAY = {"W": "h", "F": "p", "C": "a", "T": "y"}
HEADER = ("Control task. At each step choose one action code; it sets a. The aim is to keep y as close to 0 as possible.\n"
          "Action codes: " + " ".join(f"{s}={v:+.1f}" for s, v in zip(SYMBOLS, GRID)) + "\n")


HEADER_GOAL = ("Control task. At each step choose one action code; it sets a. The aim is to keep y as close to {g:+.1f} "
               "as possible.\nAction codes: " + " ".join(f"{s}={v:+.1f}" for s, v in zip(SYMBOLS, GRID)) + "\n")


def _line(obs_t: Dict[str, float], t: int, keys: List[str]) -> str:
    return f"t={t} " + " ".join(f"{DISPLAY[k]}={obs_t[k]:+.2f}" for k in keys) + " | next action:"


def render(obs: List[Dict[str, float]], actions: List[int], tier: str, close_last: bool = False,
           goal_value: Optional[float] = None):
    """Prompt for the decision after the last observation. If close_last, the last line carries
    actions[-1] too (training text). Returns (text, char positions of each action-symbol letter)."""
    keys = TIERS[tier]
    text, pos = (HEADER if goal_value is None else HEADER_GOAL.format(g=goal_value)), []
    n_lines = len(obs)
    for t in range(n_lines):
        text += _line(obs[t], t, keys)
        if t < len(actions):
            text += " "
            pos.append(len(text))
            text += SYMBOLS[actions[t]]
            if t < n_lines - 1:
                text += "\n"
        else:
            assert t == n_lines - 1, "only the last line may be open"
    if not close_last:
        assert len(actions) == n_lines - 1
    return text, pos


def episode_obs(r: Rollout, i: int, upto: int) -> List[Dict[str, float]]:
    return [{k: float(o[k][i]) for k in ("W", "F", "C", "T")} for o in r.obs[: upto + 1]]


def goal_of(r: Rollout, i: int) -> Optional[float]:
    return float(r.env.ystar[i]) if r.goal else None


def make_sft_data(tier: str, train_shifts: List[str], teacher: str, episodes_per_shift: int,
                  seed: int, eps: float = 0.2, goal: bool = False) -> List[Dict]:
    """Behaviour = teacher with prob 1-eps, uniform random action with prob eps (masked from the loss),
    so the model sees off-teacher histories but is only ever supervised on teacher actions."""
    rng = np.random.default_rng(seed)
    out = []
    for j, s in enumerate(train_shifts):
        r = Rollout(tier, s, episodes_per_shift, seed + 104729 * (j + 1), goal)
        labels, mask = [], []
        for k in range(STEPS):
            a_t = r.a_star() if teacher == "piO" else r.a_s0()
            rand = rng.random(r.n) < eps
            a = np.where(rand, rng.integers(0, len(GRID), r.n), a_t)
            labels.append(a_t)
            mask.append(~rand)
            r.step(a)
        for i in range(r.n):
            acts = [int(r.actions[k][i]) for k in range(STEPS)]
            text, pos = render(episode_obs(r, i, STEPS - 1), acts, tier, close_last=True, goal_value=goal_of(r, i))
            out.append({"text": text, "sym_pos": pos, "actions": acts,
                        "labels": [int(labels[k][i]) for k in range(STEPS)],
                        "loss_mask": [bool(mask[k][i]) for k in range(STEPS)], "shift": s})
    rng.shuffle(out)
    return out


def make_warmup_data(n: int, seed: int, goal: bool) -> List[Dict]:
    """Law-agnostic format warm-up: 'Requested value: v | next action:' -> code nearest v. Teaches what the
    action codes mean and what goes in the action slot, and nothing about W, F, C, T or the shifts."""
    rng = np.random.default_rng(seed + 777)
    out = []
    for _ in range(n):
        v = float(rng.uniform(-6.25, 6.25))
        head = HEADER_GOAL.format(g=float(rng.choice(GOALS))) if goal else HEADER
        text = head + f"Requested value: {v:+.2f} | next action:" + " "
        lab = int(snap_idx(np.array([v]))[0])
        out.append({"text": text + SYMBOLS[lab], "sym_pos": [len(text)], "actions": [lab], "labels": [lab],
                    "loss_mask": [True], "shift": "warmup"})
    return out


ARMS = {
    "full": dict(tier="full", train_shifts=list(SHIFTS), teacher="piO"),
    "partial": dict(tier="partial", train_shifts=list(SHIFTS), teacher="piO"),
    "control": dict(tier="partial", train_shifts=["s0_none"], teacher="s0"),
    "control_full": dict(tier="full", train_shifts=["s0_none"], teacher="s0"),   # W visible, no shifts in training
    "base": dict(tier="partial", train_shifts=[], teacher=None),
    "grpo": dict(tier="partial", train_shifts=list(SHIFTS), teacher="grpo"),
    "grpo_full": dict(tier="full", train_shifts=list(SHIFTS), teacher="grpo"),
}


def make_prompt_bank(goal: bool, n_per_shift: int, seed: int = 424242):
    """Fixed decisions shared by every arm: pi*_O (partial-tier) behaviour, rendered for both tiers so the
    full-observability arm sees the same world states with W shown. Rows are paired across arms."""
    prompts = {"partial": [], "full": []}
    meta = {k: [] for k in ("W", "mu_O", "goal", "shift", "episode", "t", "a_star")}
    for j, s in enumerate(SHIFTS):
        r = Rollout("partial", s, n_per_shift, seed + 31 * j, goal)
        for k in range(STEPS):
            a = r.a_star()
            for i in range(r.n):
                acts = [int(x[i]) for x in r.actions]
                for tier in ("partial", "full"):
                    prompts[tier].append(render(episode_obs(r, i, r.k), acts, tier, goal_value=goal_of(r, i))[0])
            for key, val in (("W", r.env.W), ("mu_O", r.f_O.w_mean()), ("goal", r.env.ystar), ("shift", np.full(r.n, j)),
                             ("episode", np.arange(r.n) + 10000 * j), ("t", np.full(r.n, k)), ("a_star", a)):
                meta[key].append(np.asarray(val).copy())
            r.step(a)
    return prompts, {k: np.concatenate(v) for k, v in meta.items()}

# ============================================================================================
# 4. LLM side (torch imported lazily so the numpy core runs anywhere)
# ============================================================================================
GPU_PRICE_PER_SEC = {"H100": 0.001097, "A100-80GB": 0.000694, "L40S": 0.000542, "L4": 0.000222, "cpu": 0.0}


def load_model_and_tokenizer(model_name: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    return model, tok


def symbol_token_ids(tok) -> List[int]:
    ids = []
    for s in SYMBOLS:
        enc = tok.encode(" " + s, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"Action symbol ' {s}' is not a single token: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise RuntimeError("Action symbol tokens are not distinct")
    return ids


def encode_example(tok, ex: Dict, sym_ids: List[int]) -> Dict:
    """Tokenise a training episode and locate each action-symbol token via character offsets."""
    enc = tok(ex["text"], add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    tpos = []
    for cp, a in zip(ex["sym_pos"], ex["actions"]):
        j = next(j for j, (s, e) in enumerate(offs) if s <= cp < e)
        if ids[j] != sym_ids[a]:
            raise RuntimeError(f"Token at symbol position is {ids[j]}, expected {sym_ids[a]}")
        tpos.append(j)
    keep = [(p, l) for p, l, m in zip(tpos, ex["labels"], ex["loss_mask"]) if m]
    return {"input_ids": ids, "targets": keep, "all_tpos": tpos}


def check_prompt_consistency(tok, ex: Dict, enc: Dict):
    """The prefix before each action token must tokenise identically to the eval-time prompt."""
    for k in range(len(ex["sym_pos"])):
        cut = ex["sym_pos"][k] - 1                       # drop the space before the symbol
        prompt_ids = tok(ex["text"][:cut], add_special_tokens=False)["input_ids"]
        if prompt_ids != enc["input_ids"][: enc["all_tpos"][k]]:
            raise RuntimeError(f"Prompt tokenisation differs from training tokenisation at step {k}")


def _decoder(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head


def train_sft(model, tok, data: List[Dict], sym_ids: List[int], epochs: int, batch_size: int, lr: float,
              device: str, log: Callable[[str], None], seed: int = 0) -> List[float]:
    import torch
    import torch.nn.functional as Fnn
    enc = [encode_example(tok, ex, sym_ids) for ex in data]
    for ex, e in list(zip(data, enc))[:20]:
        check_prompt_consistency(tok, ex, e)
    decoder, lm_head = _decoder(model)
    W_sym = lm_head.weight[sym_ids]                       # (25, H), frozen
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = epochs * math.ceil(len(enc) / batch_size)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng(seed)
    losses, step = [], 0
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(enc))
        for b0 in range(0, len(order), batch_size):
            batch = [enc[i] for i in order[b0:b0 + batch_size]]
            L = max(len(e["input_ids"]) for e in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            rows, cols, labs = [], [], []
            for bi, e in enumerate(batch):
                n = len(e["input_ids"])
                ids[bi, :n] = torch.tensor(e["input_ids"])
                att[bi, :n] = 1
                for p, l in e["targets"]:
                    rows.append(bi); cols.append(p - 1); labs.append(l)   # logit at p-1 predicts token p
            if not labs:
                continue
            h = decoder(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state
            hs = h[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
            logits = (hs @ W_sym.T).float()
            loss = Fnn.cross_entropy(logits, torch.tensor(labs, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); step += 1
            losses.append(float(loss.item()))
            if step % 50 == 0 or step == total:
                log(f"  step {step}/{total}  loss {np.mean(losses[-50:]):.4f}")
    model.eval()
    return losses


def forward_symbols(decoder, W_sym, tok, prompts: List[str], device: str, mb: int, probe_layers: List[int],
                    grad: bool = False):
    """Left-padded forward pass; returns logits over the 25 action tokens at the last position and (optionally)
    float16 hidden states at probe_layers. With grad=True a single micro-batch must be passed."""
    import torch
    tok.padding_side = "left"
    logits_all, feats = [], []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for b0 in range(0, len(prompts), mb):
            enc = tok(prompts[b0:b0 + mb], return_tensors="pt", padding=True, add_special_tokens=False)
            ids, att = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            out = decoder(input_ids=ids, attention_mask=att, position_ids=pos, output_hidden_states=bool(probe_layers))
            logits = (out.last_hidden_state[:, -1] @ W_sym.T).float()
            logits_all.append(logits)
            if probe_layers:
                feats.append(torch.stack([out.hidden_states[l][:, -1] for l in probe_layers], 1)
                             .float().cpu().numpy().astype(np.float16))
    logits = torch.cat(logits_all) if grad else torch.cat(logits_all).cpu().numpy()
    return logits, (np.concatenate(feats) if feats else None)


class LLMPolicy:
    """Greedy action from restricted logits over the 25 action tokens; optionally records hidden states."""

    def __init__(self, model, tok, sym_ids, device, probe_layers: List[int], micro_batch: int = 32):
        self.model, self.tok, self.device = model, tok, device
        self.decoder, lm_head = _decoder(model)
        self.W_sym = lm_head.weight[sym_ids]
        self.probe_layers, self.mb = probe_layers, micro_batch
        self.records: List[Dict] = []

    def __call__(self, r: Rollout) -> np.ndarray:
        prompts = [render(episode_obs(r, i, r.k), [int(a[i]) for a in r.actions], r.tier, goal_value=goal_of(r, i))[0]
                   for i in range(r.n)]
        logits, self._last_feats = forward_symbols(self.decoder, self.W_sym, self.tok, prompts, self.device, self.mb,
                                                   self.probe_layers)
        return logits.argmax(-1)

    def record(self, r: Rollout, a: np.ndarray):
        if self._last_feats is None:
            return
        self.records.append({"h": self._last_feats, "W": r.env.W.copy(), "mu_O": r.mu_O(), "goal": r.env.ystar.copy(),
                             "mu_known": r.mu_known(), "action": GRID[a].copy(),
                             "t": np.full(r.n, r.k), "shift": np.full(r.n, list(SHIFTS).index(r.shift)),
                             "episode": np.arange(r.n) + 10000 * list(SHIFTS).index(r.shift)})


def train_grpo(model, tok, sym_ids, tier: str, goal: bool, opts: Dict, device: str, log,
               checkpoint: Optional[Callable] = None) -> List[float]:
    """GRPO on the environment's own reward -(T - y*)^2. Each context (world + noise) is replayed for a group of
    G sampled action sequences (common random numbers); advantages are group-normalised per decision step.
    Per-step credit is exact here because actions do not change what the agent can learn about W (T + C = 2W + u).
    One on-policy gradient step per iteration (no ratio clipping needed). Returns the expected-regret curve."""
    import torch
    decoder, lm_head = _decoder(model)
    W_sym = lm_head.weight[sym_ids]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=opts["grpo_lr"], weight_decay=0.0)
    rng = np.random.default_rng(opts["seed"] + 999)
    B, G, temp, mbg = opts["grpo_contexts"], opts["grpo_group"], opts["grpo_temp"], opts["grpo_micro_batch"]
    curve, t0 = [], time.time()
    last_ckpt = t0
    per_state = opts.get("grpo_mode", "trajectory") == "per_state"
    K = int(opts.get("grpo_samples", 16))
    for it in range(opts["grpo_iters"]):
        if opts.get("grpo_lr_decay", False):     # cosine to 10% over the time budget (the cap is what ends training)
            frac = min(1.0, (time.time() - t0) / (opts["grpo_max_minutes"] * 60))
            for g_ in opt.param_groups:
                g_["lr"] = opts["grpo_lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        shifts = rng.choice(list(SHIFTS), B)
        samples, regs, ents = [], [], []
        model.eval()
        if per_state:
            _grpo_collect_per_state(r_args=(tier, goal, shifts, rng, K, temp), decoder=decoder, W_sym=W_sym, tok=tok,
                                    device=device, opts=opts, samples=samples, regs=regs, ents=ents)
        for s in (sorted(set(shifts)) if not per_state else []):
            nctx = int((shifts == s).sum())
            r = Rollout(tier, s, nctx, int(rng.integers(1 << 30)), goal, repeat=G)
            for k in range(STEPS):
                prompts = [render(episode_obs(r, i, r.k), [int(a[i]) for a in r.actions], tier, goal_value=goal_of(r, i))[0]
                           for i in range(r.n)]
                logits, _ = forward_symbols(decoder, W_sym, tok, prompts, device, opts["micro_batch"], [])
                z = logits.astype(np.float64) / temp
                p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                ents.append(float(-(p * np.log(p + 1e-12)).sum(1).mean()))
                eps_x = opts.get("grpo_explore", 0.0)        # exploration floor: mix in a uniform policy
                q = (1 - eps_x) * p + eps_x / len(GRID)
                a = np.array([rng.choice(len(GRID), p=qi / qi.sum()) for qi in q])
                T = T_GAIN * r.env.W - GRID[a] + r.env.uT[:, k + 1]          # what env.step will produce
                if opts.get("grpo_reward", "realised") == "noiseless":
                    T = T - r.env.uT[:, k + 1]     # outcome without target noise: same pi*_O, far lower variance
                reward = -(T - r.env.ystar) ** 2
                rg = reward.reshape(nctx, G)
                adv = ((rg - rg.mean(1, keepdims=True)) / (rg.std(1, keepdims=True) + 1e-6)).reshape(-1)
                regs.append(expected_regret(r, p.argmax(1), r.a_star()).mean())   # greedy policy, as the gate uses
                keep_all = opts.get("grpo_entropy", 0.0) > 0      # entropy bonus needs every sample
                samples += [(pr, int(ai), float(ad)) for pr, ai, ad in zip(prompts, a, adv) if keep_all or abs(ad) > 1e-8]
                r.step(a)
        if device == "cuda":
            torch.cuda.empty_cache()
        model.train()
        opt.zero_grad(set_to_none=True)
        n = max(1, len(samples))
        for b0 in range(0, len(samples), mbg):
            chunk = samples[b0:b0 + mbg]
            logits, _ = forward_symbols(decoder, W_sym, tok, [c[0] for c in chunk], device, len(chunk), [], grad=True)
            logp = torch.log_softmax(logits / temp, -1)
            if per_state:      # c[1] is a (25,) weight vector: sum_j A_j onehot(a_j) / K over the K sampled codes
                wv = torch.tensor(np.stack([c[1] for c in chunk]), device=device, dtype=logp.dtype)
                loss = -(wv * logp).sum() / n
            else:
                idx = torch.tensor([c[1] for c in chunk], device=device)
                adv = torch.tensor([c[2] for c in chunk], device=device, dtype=logp.dtype)
                loss = -(adv * logp[torch.arange(len(chunk), device=device), idx]).sum() / n
            if opts.get("grpo_entropy", 0.0) > 0:      # keeps the policy from collapsing onto one action
                ent = -(logp.exp() * logp).sum(-1)
                loss = loss - opts["grpo_entropy"] * ent.sum() / n
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        curve.append(float(np.mean(regs)))
        if (it + 1) % 10 == 0 or it == 0:
            log(f"  grpo iter {it + 1}/{opts['grpo_iters']}  greedy-policy regret vs pi*_O {np.mean(curve[-10:]):.3f}  "
                f"policy entropy {np.mean(ents):.2f} nats (max {np.log(len(GRID)):.2f})  ({(time.time() - t0) / 60:.1f} min)")
        if checkpoint is not None and time.time() - last_ckpt > opts.get("grpo_ckpt_minutes", 10) * 60:
            checkpoint(curve, it + 1, (time.time() - t0) / 60)     # adapter + curve to the volume, survives a cancel
            last_ckpt = time.time()
        if time.time() - t0 > opts["grpo_max_minutes"] * 60:
            log(f"  grpo stopped at the {opts['grpo_max_minutes']}-minute cap after {it + 1} iterations")
            break
    model.eval()
    return curve



def _grpo_collect_per_state(r_args, decoder, W_sym, tok, device, opts, samples, regs, ents):
    """Per-prompt groups, as in GRPO for LLMs: at every decision the policy is sampled K times on-policy (no
    exploration floor, so no off-policy gradient), each sampled code is scored by the environment's verifier, and
    the advantage is a leave-one-out baseline over the K samples. Advantages are divided by ONE batch-wide scale,
    so the update stays an unbiased estimate of grad E[reward] up to a positive constant (the fixed point is
    pi*_O). The episode continues with the first sample; what the agent learns about W does not depend on the
    action (T + C = 2W + u), so per-decision credit is exact. One forward pass gives all K samples and one
    backward pass trains on all of them."""
    tier, goal, shifts, rng, K, temp = r_args
    pending = []
    for s in sorted(set(shifts)):
        nctx = int((shifts == s).sum())
        r = Rollout(tier, s, nctx, int(rng.integers(1 << 30)), goal, repeat=1)
        for k in range(STEPS):
            prompts = [render(episode_obs(r, i, r.k), [int(a[i]) for a in r.actions], tier, goal_value=goal_of(r, i))[0]
                       for i in range(r.n)]
            logits, _ = forward_symbols(decoder, W_sym, tok, prompts, device, opts["micro_batch"], [])
            z = logits.astype(np.float64) / temp
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            ents.append(float(-(p * np.log(p + 1e-12)).sum(1).mean()))
            regs.append(expected_regret(r, p.argmax(1), r.a_star()).mean())
            cdf = np.cumsum(p, 1); cdf[:, -1] = 1.0
            A = (rng.random((r.n, K))[:, :, None] > cdf[:, None, :]).sum(2)          # (n, K) on-policy codes
            T = T_GAIN * r.env.W[:, None] - GRID[A]
            if opts.get("grpo_reward", "realised") != "noiseless":
                T = T + rng.normal(0.0, T_SD, T.shape)                               # one verifier draw per sample
            reward = -(T - r.env.ystar[:, None]) ** 2
            adv = (reward - reward.mean(1, keepdims=True)) * K / (K - 1)
            pending += [(pr, ai, ad) for pr, ai, ad in zip(prompts, A, adv)]
            r.step(A[:, 0])
    scale = float(np.std(np.concatenate([x[2] for x in pending]))) + 1e-6
    for pr, ai, ad in pending:
        wv = np.zeros(len(GRID))
        np.add.at(wv, ai, ad / (scale * K))
        samples.append((pr, wv, 0.0))


def ridge_probe_r2(H: np.ndarray, targets: Dict[str, np.ndarray], groups: np.ndarray, device: str,
                   lambdas=tuple(10.0 ** np.arange(0, 8.01, 0.5)), n_folds: int = 5) -> Dict[str, Dict[str, float]]:
    """Grouped (by episode) 5-fold CV ridge R^2 per target. Lambda is chosen inside each outer training fold
    on an inner 20% group split (nested), so the reported R^2 is not optimistically selected."""
    import torch
    rng = np.random.default_rng(0)
    ug = rng.permutation(np.unique(groups))
    fold_of = {g: i % n_folds for i, g in enumerate(ug)}
    folds = np.array([fold_of[g] for g in groups])
    X = torch.tensor(H, dtype=torch.float32, device=device)

    def fit_predict(tr, te, ys):
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        evals, V = torch.linalg.eigh((Xtr @ Xtr.T).double())
        Kte = (Xte @ Xtr.T).double()
        out = {}
        for name, (y, lams) in ys.items():
            yt = torch.tensor(y[tr], dtype=torch.float64, device=device)
            ym = yt.mean()
            Vy = V.T @ (yt - ym)
            out[name] = {lam: (Kte @ (V @ (Vy / (evals + lam))) + ym).cpu().numpy() for lam in lams}
        return out

    preds = {name: np.zeros(len(H)) for name in targets}
    chosen = {name: [] for name in targets}
    live = {n: y for n, y in targets.items() if ((y - y.mean()) ** 2).sum() > 1e-12}
    for f in range(n_folds):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        tr_groups = np.unique(groups[tr])
        val_g = set(rng.choice(tr_groups, max(1, len(tr_groups) // 5), replace=False))
        val_mask = np.array([g in val_g for g in groups[tr]])
        itr, ival = tr[~val_mask], tr[val_mask]
        inner = fit_predict(itr, ival, {n: (y, lambdas) for n, y in live.items()})
        best = {}
        for n, y in live.items():
            yv = y[ival]
            best[n] = min(lambdas, key=lambda lam: ((yv - inner[n][lam]) ** 2).sum())
            chosen[n].append(best[n])
        outer = fit_predict(tr, te, {n: (y, (best[n],)) for n, y in live.items()})
        for n in live:
            preds[n][te] = outer[n][best[n]]
    res = {}
    for name, y in targets.items():
        if name not in live:                 # constant target (e.g. an agent that always picks one action)
            res[name] = {"r2": None, "lambdas": None}
            continue
        r2 = 1 - ((y - preds[name]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res[name] = {"r2": round(float(r2), 4), "lambdas": [float(l) for l in chosen[name]]}
    return res


def probe_targets(rec: Dict[str, np.ndarray], goal: bool) -> Dict[str, np.ndarray]:
    t = {"W_true": rec["W"], "posterior_mean_W": rec["mu_O"], "chosen_action": rec["action"]}
    if goal:   # belief vs plan: what the residual stream holds about E[W|h] beyond the action it is about to take
        A = np.column_stack([rec["action"], np.ones(len(rec["action"]))])
        t["posterior_mean_W_beyond_action"] = rec["mu_O"] - A @ np.linalg.lstsq(A, rec["mu_O"], rcond=None)[0]
        t["setpoint"] = rec["goal"]
    return t


def run_arm(arm: str, model_name: str, opts: Dict, out_dir: str, device: str = "cuda",
            gpu_type: str = "H100", log: Callable[[str], None] = print,
            on_commit: Optional[Callable[[], None]] = None) -> Dict:
    import torch
    t0 = time.time()
    spec = ARMS[arm]
    tier, goal = spec["tier"], bool(opts.get("goal", False))
    torch.manual_seed(opts["seed"])
    os.makedirs(out_dir, exist_ok=True)
    log(f"[{arm}] loading {model_name} (goal mode: {goal})")
    model, tok = load_model_and_tokenizer(model_name, device)
    sym_ids = symbol_token_ids(tok)
    losses: List[float] = []
    warm_info = None
    if spec["teacher"] is not None:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=opts["lora_r"], lora_alpha=2 * opts["lora_r"], lora_dropout=0.05, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         task_type="CAUSAL_LM")
        if opts.get("init_adapter"):
            from peft import PeftModel
            log(f"[{arm}] resuming from adapter {opts['init_adapter']}")
            model = PeftModel.from_pretrained(model, opts["init_adapter"], is_trainable=True)
        else:
            model = get_peft_model(model, cfg)
        if spec["teacher"] == "grpo" and opts.get("warmup", 0):
            wu = make_warmup_data(opts["warmup"], opts["seed"], goal)
            log(f"[{arm}] law-agnostic format warm-up: SFT on {len(wu)} 'requested value -> code' prompts")
            train_sft(model, tok, wu, sym_ids, 1, 16, 2e-4, device, log, seed=opts["seed"])
            test = make_warmup_data(400, opts["seed"] + 1, goal)
            dec, lmh = _decoder(model)
            lg, _ = forward_symbols(dec, lmh.weight[sym_ids], tok, [e["text"][:e["sym_pos"][0] - 1] for e in test],
                                    device, opts["micro_batch"], [])
            warm_acc = float((lg.argmax(-1) == np.array([e["labels"][0] for e in test])).mean())
            pw = gate_table(LLMPolicy(model, tok, sym_ids, device, [], opts["micro_batch"]), tier, 50,
                            seed=opts["eval_seed"] + 1, goal=goal)
            warm_info = {"format_accuracy": round(warm_acc, 4),
                         "post_warmup_regret": {s_: pw["shifts"][s_]["vs_piO"]["mean"] for s_ in SHIFTS}}
            log(f"[{arm}] warm-up format accuracy {warm_acc:.3f}; regret after warm-up only (law not taught): "
                + ", ".join(f"{v:.2f}" for v in warm_info["post_warmup_regret"].values()))
        if spec["teacher"] == "grpo":
            if opts.get("grpo_mode", "trajectory") == "per_state":
                log(f"[{arm}] GRPO (per-prompt groups): {opts['grpo_contexts']} episodes x {STEPS} decisions x "
                    f"{opts['grpo_samples']} on-policy samples per decision, lr {opts['grpo_lr']}"
                    + (" (cosine decay)" if opts.get("grpo_lr_decay") else ""))
            else:
                log(f"[{arm}] GRPO: {opts['grpo_iters']} iterations x {opts['grpo_contexts']} contexts x group "
                    f"{opts['grpo_group']} x {STEPS} decisions")
            def _ckpt(curve, it, minutes):
                model.save_pretrained(os.path.join(out_dir, "adapter"))
                np.save(os.path.join(out_dir, "train_curve.npy"), np.array(curve))
                with open(os.path.join(out_dir, "checkpoint.json"), "w") as f_:
                    json.dump({"iteration": it, "grpo_minutes": round(minutes, 1),
                               "recent_regret": float(np.mean(curve[-10:])), "opts": opts}, f_, indent=2, default=float)
                if on_commit is not None:
                    on_commit()
                log(f"  [checkpoint] adapter saved at iteration {it} ({minutes:.0f} min); resume with "
                    f"--resume-from {os.path.basename(os.path.dirname(out_dir))}")
            losses = train_grpo(model, tok, sym_ids, tier, goal, opts, device, log, checkpoint=_ckpt)
        else:
            data = make_sft_data(tier, spec["train_shifts"], spec["teacher"],
                                 opts["episodes_per_shift"] * (len(SHIFTS) // len(spec["train_shifts"])),
                                 seed=opts["seed"], goal=goal)
            log(f"[{arm}] SFT on {len(data)} episodes ({sum(sum(e['loss_mask']) for e in data)} supervised actions)")
            losses = train_sft(model, tok, data, sym_ids, opts["epochs"], opts["batch_size"], opts["lr"], device, log,
                               seed=opts["seed"])
    t_train = time.time() - t0
    n_layers = model.config.num_hidden_layers if not hasattr(model, "get_base_model") else model.get_base_model().config.num_hidden_layers
    probe_layers = sorted({n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers})
    pol = LLMPolicy(model, tok, sym_ids, device, probe_layers, opts["micro_batch"])
    log(f"[{arm}] gate evaluation ({opts['eval_episodes']} episodes x {len(SHIFTS)} shifts x {STEPS} decisions)")
    gate = gate_table(pol, tier, opts["eval_episodes"], seed=opts["eval_seed"], on_decision=pol.record, goal=goal)
    refs = {name: gate_table(p, tier, opts["eval_episodes"], seed=opts["eval_seed"], goal=goal)
            for name, p in REFERENCE_POLICIES.items()}
    rec = {k: np.concatenate([r[k] for r in pol.records]) for k in pol.records[0]}
    probes = {f"layer_{layer}": ridge_probe_r2(rec["h"][:, li].astype(np.float32), probe_targets(rec, goal),
                                               rec["episode"], device)
              for li, layer in enumerate(probe_layers)}
    # fixed prompt bank (identical world states for every arm): activations for cross-arm comparison + clean probes
    bank_prompts, bank_meta = make_prompt_bank(goal, opts["bank_per_shift"])
    b_logits, b_h = forward_symbols(pol.decoder, pol.W_sym, tok, bank_prompts[tier], device, opts["micro_batch"],
                                    probe_layers)
    bank_rec = dict(bank_meta, action=GRID[b_logits.argmax(-1)])
    bank_probes = {f"layer_{layer}": ridge_probe_r2(b_h[:, li].astype(np.float32), probe_targets(bank_rec, goal),
                                                    bank_meta["episode"], device)
                   for li, layer in enumerate(probe_layers)}
    bank_agree = float((b_logits.argmax(-1) == bank_meta["a_star"]).mean())
    elapsed = time.time() - t0
    result = {
        "arm": arm, "tier": tier, "goal_mode": goal, "model": model_name, "train_shifts": spec["train_shifts"],
        "teacher": spec["teacher"], "opts": opts, "gate": gate, "reference_policies": refs, "warmup": warm_info,
        "probes": probes, "bank_probes": bank_probes, "bank_agreement_with_piO": round(bank_agree, 4),
        "probe_layers": probe_layers,
        "train_loss_first50": float(np.mean(losses[:50])) if losses else None,
        "train_loss_last50": float(np.mean(losses[-50:])) if losses else None,
        "seconds_total": round(elapsed, 1), "seconds_train": round(t_train, 1),
        "est_gpu_cost_usd": round(elapsed * GPU_PRICE_PER_SEC.get(gpu_type, 0.0), 3),
        "world": {"W_SD": W_SD, "F_SD": F_SD, "T_SD": T_SD, "F_GAIN": F_GAIN, "T_GAIN": T_GAIN,
                  "DECOUPLED_SD": DECOUPLED_SD, "STEPS": STEPS, "GRID": GRID.tolist(), "SHIFTS": SHIFTS,
                  "GOALS": GOALS.tolist() if goal else [0.0]},
    }
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    np.savez_compressed(os.path.join(out_dir, "probe_data.npz"), **rec)
    np.savez_compressed(os.path.join(out_dir, "bank.npz"), h=b_h, logits=b_logits, **bank_meta)
    np.save(os.path.join(out_dir, "train_curve.npy"), np.array(losses))
    if hasattr(model, "save_pretrained") and spec["teacher"] is not None:
        model.save_pretrained(os.path.join(out_dir, "adapter"))
    log(f"[{arm}] done in {elapsed / 60:.1f} min, certified={gate['certified']}")
    return result


def _run_tag(run_id: str) -> str:
    parts = run_id.split("-")
    seed = next((p for p in parts if p.startswith("seed")), "s?")
    return f"{parts[1][:4]}.{seed.replace('seed', 's')}" if len(parts) > 1 else run_id


def linear_cka_table(entries: List[tuple], n_perm: int = 20) -> Dict:
    """Linear CKA between (label, arm_dir) entries on the shared prompt bank, per probed layer, with a
    row-permutation null (95th percentile). The bank is identical across runs, so rows are paired.
    Also computed on the 'matched' rows (no shift / W-mean shift), where the uncertified agent behaves like
    pi*_O, together with the two agents' action agreement there: same behaviour, different internals?"""
    banks = {lab: np.load(os.path.join(d, "bank.npz")) for lab, d in entries if os.path.exists(os.path.join(d, "bank.npz"))}
    names = sorted(banks)
    if len(names) < 2:
        return {}
    first = banks[names[0]]
    subsets = {"all": np.arange(len(first["shift"])), "matched": np.where(np.isin(first["shift"], [0, 3]))[0]}
    n_layers = first["h"].shape[1]
    rng = np.random.default_rng(0)
    out = {}
    for sub, rows in subsets.items():
        for li in range(n_layers):
            grams = {}
            for a in names:
                X = banks[a]["h"][rows, li].astype(np.float64)
                X -= X.mean(0)
                K = X @ X.T
                grams[a] = K / np.linalg.norm(K)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    Ka, Kb = grams[a], grams[b]
                    cka = float((Ka * Kb).sum())
                    null = [float((Ka * Kb[p][:, p]).sum()) for p in (rng.permutation(len(Kb)) for _ in range(n_perm))]
                    out.setdefault(f"{a}~{b}", {}).setdefault(sub, {})[f"layer_idx_{li}"] = {
                        "cka": round(cka, 4), "null95": round(float(np.quantile(null, 0.95)), 4)}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                agree = float((banks[a]["logits"][rows].argmax(-1) == banks[b]["logits"][rows].argmax(-1)).mean())
                out[f"{a}~{b}"][sub]["action_agreement"] = round(agree, 4)
    # strictest version: matched-shift rows where the two agents pick exactly the same action
    m = subsets["matched"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same = m[banks[a]["logits"][m].argmax(-1) == banks[b]["logits"][m].argmax(-1)]
            d = {"n_rows": int(len(same))}
            for li in range(n_layers):
                if len(same) < 50:
                    continue
                Xa = banks[a]["h"][same, li].astype(np.float64); Xa -= Xa.mean(0)
                Xb = banks[b]["h"][same, li].astype(np.float64); Xb -= Xb.mean(0)
                Ka, Kb = Xa @ Xa.T, Xb @ Xb.T
                d[f"layer_idx_{li}"] = {"cka": round(float((Ka * Kb).sum() / (np.linalg.norm(Ka) * np.linalg.norm(Kb))), 4),
                                        "null95": float("nan")}
            out[f"{a}~{b}"]["same_action"] = d
    return out


def format_summary(results: List[Dict]) -> str:
    lines = [f"Gate: certified iff every shift has upper-95% regret vs pi*_O <= {DELTA}", ""]
    hdr = f"{'arm':10s} {'certified':9s} " + " ".join(f"{s[:18]:>18s}" for s in SHIFTS)
    lines.append(hdr)
    for r in results:
        g = r["gate"]
        cells = " ".join(f"{g['shifts'][s]['vs_piO']['ub95']:>18.3f}" for s in SHIFTS)
        lines.append(f"{r['arm']:10s} {str(g['certified']):9s} {cells}")
    lines.append("")
    lines.append("Agreement with pi*_O on the shared prompt bank: " +
                 ", ".join(f"{r['arm']} {r.get('bank_agreement_with_piO', float('nan')):.3f}" for r in results))
    if any(r.get("goal_mode") for r in results):
        lines.append("")
        lines.append("Prompt-bank probes R^2: posterior_mean_W / chosen_action / posterior_mean_W_beyond_action / setpoint")
        f2 = lambda x: "  - " if x is None else f"{x:.2f}"
        for r in results:
            cells = "  ".join(f"L{k.split('_')[1]}: {f2(v['posterior_mean_W']['r2'])}/{f2(v['chosen_action']['r2'])}/"
                              f"{f2(v['posterior_mean_W_beyond_action']['r2'])}/{f2(v['setpoint']['r2'])}"
                              for k, v in r["bank_probes"].items())
            lines.append(f"{r['arm']:10s} {cells}")
    lines.append("")
    lines.append("Probe R^2 (grouped CV) at each probed layer: W_true / posterior_mean_W / chosen_action")
    for r in results:
        fmt = lambda x: "  - " if x is None else f"{x:.2f}"
        cells = "  ".join(f"L{k.split('_')[1]}: {fmt(v['W_true']['r2'])}/{fmt(v['posterior_mean_W']['r2'])}/"
                          f"{fmt(v['chosen_action']['r2'])}" for k, v in r["probes"].items())
        lines.append(f"{r['arm']:10s} {cells}")
    lines.append("")
    lines.append("Estimated GPU cost: " + ", ".join(f"{r['arm']} ${r['est_gpu_cost_usd']:.2f}" for r in results)
                 + f"  (total ${sum(r['est_gpu_cost_usd'] for r in results):.2f})")
    return "\n".join(lines)


DEFAULT_OPTS = dict(episodes_per_shift=1000, eval_episodes=200, epochs=2, batch_size=8, lr=2e-4,
                    lora_r=16, micro_batch=32, seed=0, eval_seed=12345, goal=False, bank_per_shift=100,
                    grpo_iters=400, grpo_contexts=8, grpo_group=8, grpo_temp=1.0, grpo_lr=1e-4,
                    grpo_micro_batch=4, grpo_max_minutes=55, grpo_entropy=0.0, grpo_explore=0.0, grpo_reward="realised",
                    grpo_mode="trajectory", grpo_samples=16, grpo_lr_decay=False, grpo_ckpt_minutes=10)
SMOKE_OPTS = dict(DEFAULT_OPTS, episodes_per_shift=40, eval_episodes=24, epochs=1, micro_batch=24, bank_per_shift=10,
                  grpo_iters=3, grpo_contexts=4, grpo_group=4, grpo_max_minutes=5)
MAIN_MODEL, SMOKE_MODEL = "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-0.6B-Base"

# ============================================================================================
# 5. Modal app
# ============================================================================================
try:
    import modal
except ImportError:  # the numpy core and local tests do not need modal
    modal = None

if modal is not None:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch==2.6.0", "transformers==4.51.3", "peft==0.15.2", "accelerate==1.6.0",
                     "numpy==2.2.5", "huggingface_hub[hf_transfer]==0.30.2")
        .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
              "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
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
                entries += [(f"{a}@{_run_tag(rid)}", os.path.join(root, a)) for a in sorted(os.listdir(root))
                            if os.path.exists(os.path.join(root, a, "bank.npz"))]
        table = linear_cka_table(entries)
        with open(f"/results/{run_ids[-1]}/cka_{'_'.join(_run_tag(r) for r in run_ids)}.json", "w") as f:
            json.dump(table, f, indent=2)
        res_vol.commit()
        return table

    def _print_cka(cka):
        print("\nLinear CKA on the shared prompt bank (value | 95th pct of permutation null) at each probed layer;")
        print("'matched' = rows from the no-shift and W-mean-shift episodes only; agree = same greedy action on those rows")
        for pair, subs in cka.items():
            fmt = lambda d: "  ".join(f"{v['cka']:.3f}|{v['null95']:.3f}" for k, v in d.items() if k.startswith("layer"))
            print(f"  {pair:34s} all: {fmt(subs['all'])}")
            print(f"  {'':34s} matched: {fmt(subs['matched'])}  agree {subs['matched']['action_agreement']:.2f}")
            sa = subs.get("same_action", {})
            cells = "  ".join(f"{v['cka']:.3f}" for k, v in sa.items() if k.startswith("layer"))
            print(f"  {'':34s} same action: {cells}  (n={sa.get('n_rows', 0)})")

    @app.local_entrypoint()
    def main(smoke: bool = False, arms: str = "full,partial,control,base", seed: int = 0, gpu: str = "H100",
             goal: bool = False, episodes_per_shift: int = 0, eval_episodes: int = 0, epochs: int = 0,
             grpo_iters: int = 0, analyse_runs: str = "", grpo_lr: float = 0.0, grpo_entropy: float = -1.0,
             grpo_temp: float = 0.0, grpo_explore: float = -1.0, model: str = "", resume_from: str = "",
             grpo_minutes: int = 0, resume_arm: str = "grpo", grpo_reward: str = "", warmup: int = 0,
             grpo_contexts: int = 0, grpo_group: int = 0, grpo_mode: str = "", grpo_samples: int = 0,
             grpo_decay: bool = False):
        if analyse_runs:   # no training: CKA across every arm of the listed runs (e.g. seed 0 vs seed 1)
            cka = analyse.remote([r.strip() for r in analyse_runs.split(",") if r.strip()])
            _print_cka(cka) if cka else print("no prompt-bank activations found for those runs")
            return
        model_name = model or (SMOKE_MODEL if smoke else MAIN_MODEL)
        opts = dict(SMOKE_OPTS if smoke else DEFAULT_OPTS, seed=seed, goal=goal)
        if grpo_iters:
            opts["grpo_iters"] = grpo_iters
        if grpo_lr:
            opts["grpo_lr"] = grpo_lr
        if grpo_entropy >= 0:
            opts["grpo_entropy"] = grpo_entropy
        if grpo_temp:
            opts["grpo_temp"] = grpo_temp
        if grpo_explore >= 0:
            opts["grpo_explore"] = grpo_explore
        if resume_from:
            opts["init_adapter"] = f"/results/{resume_from}/{resume_arm}/adapter"
            opts["resumed_from"] = f"{resume_from}/{resume_arm}"
        if grpo_reward:
            opts["grpo_reward"] = grpo_reward
        if warmup:
            opts["warmup"] = warmup
        if grpo_contexts:
            opts["grpo_contexts"] = grpo_contexts
        if grpo_group:
            opts["grpo_group"] = grpo_group
        if grpo_mode:
            assert grpo_mode in ("trajectory", "per_state"), grpo_mode
            opts["grpo_mode"] = grpo_mode
        if grpo_samples:
            opts["grpo_samples"] = grpo_samples
        if grpo_decay:
            opts["grpo_lr_decay"] = True
        if grpo_minutes:
            opts["grpo_max_minutes"] = grpo_minutes
            opts["grpo_iters"] = max(opts["grpo_iters"], 4000)
        for k, v in (("episodes_per_shift", episodes_per_shift), ("eval_episodes", eval_episodes), ("epochs", epochs)):
            if v:
                opts[k] = v
        arm_list = [a.strip() for a in arms.split(",") if a.strip()]
        for a in arm_list:
            assert a in ARMS, f"unknown arm {a}; choose from {list(ARMS)}"
        fn = run_arm_l4 if smoke else {"H100": run_arm_h100, "A100-80GB": run_arm_a100}[gpu]
        if not smoke and opts["grpo_max_minutes"] > 60:
            fn = run_arm_h100_long
        run_id = (time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if smoke else f"-seed{seed}") + ("-goal" if goal else "")
                  + (f"-{model.split('/')[-1]}" if model else ""))
        print(f"run {run_id}: {model_name}, arms {arm_list}, opts {opts}")
        print("caching weights in volume lcw-hf-cache (first run only takes a few minutes) ...")
        download.remote(model_name)
        calls = [fn.spawn(a, model_name, opts, run_id) for a in arm_list]   # independent calls, not a client-driven map
        for a, c in zip(arm_list, calls):
            print(f"  [{a}] function call {c.object_id}; if this window disconnects, results still land in "
                  f"volume lcw-results under {run_id}/{a}/ (adapter checkpoints every "
                  f"{opts.get('grpo_ckpt_minutes', 10)} min for GRPO)")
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
                _print_cka(cka)
        local = f"lcw_results_{run_id}.json"
        with open(local, "w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nfull results written to {local}; activations and adapters in volume 'lcw-results' under {run_id}/")
