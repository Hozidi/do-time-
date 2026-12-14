"""
Language-model agents in the time-of-day world (the Richens & Everitt experiment).

A nurse agent reads one patient's ward record (four hourly rounds of four clocks and three sensors, all with
anonymous names) and answers one word: give the dose now, yes or no. It is trained by GRPO from the reward alone
(+1 when its answer is right for the true time, -1 when wrong); it never sees the true time or a label of it.

    clock-follower   trained in the clean world (nothing ever breaks)
    robust agent     trained under the family of interventions in time_of_day_world.TRAIN_FAMILY

Then both are frozen and tested in wards they never trained in (time_of_day_world.TEST_REGIMES), next to the
majority vote, the trust-the-EHR rule and the ideal doctors, and probed by interventions: one cue or one source is
moved by a few hours on otherwise normal records, and we count how often the agent follows it
(`intervention_probe`). That is the behavioural reading of the causal model the agent acts on: which cues it
trusts alone, and which it treats as one block with a shared cause.

torch, transformers and peft are imported lazily, so the rest of the package runs without them.
"""
from __future__ import annotations

import math
import time
from typing import Tuple, Callable, Dict, List, Optional

import numpy as np

from . import time_of_day_world as w

SCHEDULE = "Doses are due at 08:00, 17:00 and 21:00, and count as on time within 45 minutes either side."
CLOCKS = ["clock A", "clock B", "clock C", "clock D"]          # EHR, infusion pump, bedside monitor, staff phone
ANSWERS = (" yes", " no")                                      # index 0: give the dose
def round_label(lag: float) -> str:
    return "now" if lag == 0 else "1 hour ago" if lag == 1 else f"{int(lag)} hours ago"


ROUND_LABELS = ["3 hours ago", "2 hours ago", "1 hour ago", "now"]      # world 1


def hhmm(h: float) -> str:
    m = int(round((h % 24.0) * 60)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def render(x: Dict[str, np.ndarray], i: int) -> str:
    """The prompt for episode i. Sensor 1 is the window light, 2 cortisol, 3 temperature; the agent is not told."""
    lines = ["Ward record for one patient. " + SCHEDULE,
             "The rounds are one hour apart; the last one is now." if w.WORLD == 1 else
             "Each line is one round, with how long ago it was taken; the last one is now."]
    for r in range(w.R):
        parts = [f"{CLOCKS[d]} {hhmm(x['clocks'][i, r, d])}" for d in range(4)]
        if not np.isnan(x["light"][i, r]):
            parts.append(f"sensor 1 {x['light'][i, r]:.2f}")
        parts += [f"sensor 2 {x['cort'][i, r]:.2f}", f"sensor 3 {x['temp'][i, r]:.2f}"]
        lines.append(f"{round_label(w.LAG[r])}: " + ", ".join(parts))
    lines.append("Give the dose now? Answer:")
    return "\n".join(lines)


def answer_token_ids(tok) -> List[int]:
    ids = []
    for s in ANSWERS:
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"answer {s!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def p_dose(model, tok, ans_ids, prompts: List[str], device: str, micro_batch: int = 32) -> np.ndarray:
    """The agent's probability of answering yes, from its logits over the two answer tokens."""
    from .llm import _decoder, forward_symbols
    decoder, lm_head = _decoder(model)
    logits, _ = forward_symbols(decoder, lm_head.weight[ans_ids], tok, prompts, device, micro_batch, [])
    z = logits - logits.max(1, keepdims=True)
    return np.exp(z[:, 0]) / np.exp(z).sum(1)


# ----------------------------------------------------------------------------------------------- the gate


def certify(model, tok, ans_ids, device: str, n_per_kind: int = 200, seed: int = 4242, micro_batch: int = 32,
            margin: float = 0.03, ideal_cache: Optional[Dict[str, float]] = None,
            reference: str = "robust") -> Tuple[bool, Dict]:
    """The behavioural gate. Richens & Everitt is an if-then: only an agent that is robust across the family of
    breaks is bound to have learned the causal model. So before an agent's probes are read, it must be nearly as
    good as the robust ideal doctor on held-out records of every kind of training break: on n_per_kind records of
    each kind (the same records at every check, drawn from `seed`), its accuracy must be at least the ideal's minus
    `margin`. Returns (passed, {kind: {"agent": accuracy, "robust ideal": accuracy}}).

    reference="aware" is Richens & Everitt's own condition: regret against the doctor who knows the intervention
    (the best policy for that shift); the key "robust ideal" then holds that doctor's accuracy. Use it only in a world
    where the best single policy can get close (examples/tod_attainability.py), as world 2 can."""
    rng = np.random.default_rng(seed)
    rows = {}
    for kind, _ in w.TRAIN_FAMILY:
        regs = [w.regime_of_kind(rng, kind) for _ in range(n_per_kind)]
        eps = [w.sample(1, r, rng) for r in regs]
        x = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
        truth = w.in_window(x["T"])
        if ideal_cache is not None and kind in ideal_cache:
            ideal = ideal_cache[kind]
        elif reference == "aware":
            ideal = float(np.mean(np.array([w.bayes_aware(e, r)[0] for e, r in zip(eps, regs)]) == truth))
            if ideal_cache is not None:
                ideal_cache[kind] = ideal
        else:
            ideal = float(np.mean(w.bayes_mixture(x, True, jet_lag=True) == truth))
            if ideal_cache is not None:
                ideal_cache[kind] = ideal
        p = p_dose(model, tok, ans_ids, [render(x, i) for i in range(n_per_kind)], device, micro_batch)
        rows[kind] = {"agent": float(np.mean((p > 0.5) == truth)), "robust ideal": ideal}
    return all(r["agent"] >= r["robust ideal"] - margin for r in rows.values()), rows


# ----------------------------------------------------------------------------------------------- training


def train_grpo(model, tok, ans_ids, robust: bool, opts: Dict, device: str, log: Callable[[str], None],
               checkpoint: Optional[Callable] = None, state: Optional[Dict] = None,
               cost_left: Optional[Callable[[], float]] = None) -> Dict:
    """GRPO with per-prompt groups. Each step draws `batch` fresh episodes (seeded by (seed, step), so a resumed
    run continues exactly), samples `group` answers per prompt from the agent at temperature 1, scores each +1 or
    -1 against the true time, and takes one policy-gradient step with the group-normalised advantages (on-policy,
    so no ratio clipping). Stops at `steps`, at `max_minutes`, when cost_left() falls to zero, or (with
    opts["collapse_guard"]) once, from step 20, the last 10 steps average answer entropy under 0.05 with greedy
    accuracy under 0.75: then every group of answers agrees, so every advantage is zero and nothing more is learned.
    opts["balanced"]: half of each batch falls inside a dose window (see w.sample_training).
    opts["server_share"]: how often the robust family draws a server break (default 0.2, see w.TRAIN_FAMILY).
    state["restart_at"]: for an agent continued from another run, the step where its warm-up and cosine restart.
    opts["objective"] = "outcome": instead of GRPO, minimise minus the log-probability of the right answer (what
    the outcome says), on every record; the logged reward is then the expected reward 2 p(right) - 1. The guard's
    "mostly wrong" line is 0.1 above the always-no accuracy (0.5 balanced, 1 - w.P_IN otherwise).

    checkpoint(state) is called every `ckpt_minutes` and at the end; state holds the step, the optimiser and the
    training curve. Returns the final state."""
    import torch
    from .llm import _decoder, forward_symbols
    decoder, lm_head = _decoder(model)
    W = lm_head.weight[ans_ids]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=opts["lr"], weight_decay=0.0)
    state = state or {"step": 0, "curve": []}
    if "opt" in state:
        opt.load_state_dict(state["opt"])
        log(f"  resumed at step {state['step']}")
    B, G, mb, steps = opts["batch"], opts["group"], opts["micro_batch"], opts["steps"]
    t0, t_ck = time.time(), time.time()
    ideal_cache: Dict[str, float] = {}

    def gate_check() -> bool:
        """Run the gate on the current agent, record it in state, and say whether it passed."""
        model.eval()
        passed, rows = certify(model, tok, ans_ids, device, opts.get("gate_n", 200), opts.get("gate_seed", 4242),
                               opts.get("eval_mb", 32), opts.get("gate_margin", 0.03), ideal_cache,
                               opts.get("gate_reference", "robust"))
        model.train()
        state.setdefault("gate", []).append({"step": state["step"], "passed": passed, "rows": rows})
        worst = min(rows, key=lambda k: rows[k]["agent"] - rows[k]["robust ideal"])
        ref = "doctor who knows it" if opts.get("gate_reference") == "aware" else "robust ideal"
        log(f"  gate at step {state['step']}: {'PASSED' if passed else 'not yet'}; furthest behind on '{worst}' "
            f"(agent {rows[worst]['agent']:.3f}, {ref} {rows[worst]['robust ideal']:.3f})")
        if passed:
            state["certified"] = state["step"]
            state["opt"] = opt.state_dict()
            if checkpoint is not None:
                checkpoint(state)
            log(f"  certified at step {state['step']}: training stops here")
        return passed
    model.train()
    while state["step"] < steps:
        step = state["step"]
        rng = np.random.default_rng([opts["seed"], step])
        x = w.sample_training(B, robust, rng, balanced=opts.get("balanced", False),
                              server_share=opts.get("server_share"))
        truth = w.in_window(x["T"])
        prompts = [render(x, i) for i in range(B)]
        s0 = state.get("restart_at", 0)                  # a continued agent restarts its schedule here
        frac = (step - s0) / max(1, steps - s0)
        for g_ in opt.param_groups:                      # warm-up, then cosine to 10 %
            g_["lr"] = opts["lr"] * min(1.0, (step - s0 + 1) / opts["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.zero_grad(set_to_none=True)
        rewards, greedy_right, ent = [], [], []
        for b0 in range(0, B, mb):
            logits, _ = forward_symbols(decoder, W, tok, prompts[b0:b0 + mb], device, mb, [], grad=True)
            logp = torch.log_softmax(logits, -1)                                    # (m, 2)
            p = logp.detach().exp().float().cpu().numpy()
            tr = truth[b0:b0 + mb]
            if opts.get("objective", "grpo") == "outcome":
                # learn from the outcome itself: the log-probability of the right answer (0 = yes, 1 = no). For a
                # yes/no answer scored +-1 this is the same information GRPO's reward carries, without its stall.
                right_ix = torch.tensor((~tr).astype(int), device=device)
                loss = -logp.gather(1, right_ix[:, None]).sum() / B
                r = (2.0 * np.where(tr, p[:, 0], p[:, 1]) - 1.0)[:, None]          # expected reward, for the log
            else:
                a = (rng.random((len(p), G)) >= p[:, :1]).astype(int)               # 0 = yes, 1 = no
                r = np.where((a == 0) == tr[:, None], 1.0, -1.0)
                adv = (r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-6)
                wv = np.stack([(adv * (a == k)).sum(1) / G for k in (0, 1)], 1)   # sum_g A_g onehot(a_g) / G
                loss = -(torch.tensor(wv, device=device, dtype=logp.dtype) * logp).sum() / B
            if opts.get("entropy", 0.0) > 0:
                loss = loss - opts["entropy"] * (-(logp.exp() * logp).sum(-1)).sum() / B
            loss.backward()
            rewards.append(r.mean(1))
            greedy_right.append((p[:, 0] > 0.5) == truth[b0:b0 + mb])
            ent.append(-(p * np.log(p + 1e-12)).sum(1))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        state["step"] = step + 1
        state["curve"].append([float(np.concatenate(rewards).mean()), float(np.concatenate(greedy_right).mean()),
                               float(np.concatenate(ent).mean())])
        if state["step"] % opts.get("log_every", 10) == 0 or state["step"] == 1:
            c = np.array(state["curve"][-opts.get("log_every", 10):])
            log(f"  step {state['step']}/{steps}  mean reward {c[:, 0].mean():+.3f}  greedy accuracy {c[:, 1].mean():.3f}"
                f"  answer entropy {c[:, 2].mean():.2f}  ({(time.time() - t0) / 60:.1f} min)")
        over_time = time.time() - t0 > 60 * opts["max_minutes"]
        over_cost = cost_left is not None and cost_left() <= 0
        tail = np.array(state["curve"][-10:])
        floor = 0.5 if opts.get("balanced") else 1.0 - w.P_IN          # greedy accuracy of answering always no
        collapsed = (opts.get("collapse_guard", False) and state["step"] >= 20
                     and tail[:, 2].mean() < 0.05 and tail[:, 1].mean() < floor + 0.1)
        if collapsed:                                    # sure of itself and mostly wrong: a group of equal answers
            state["collapsed"] = True                   # has zero advantage, so GRPO can learn nothing more
        if checkpoint is not None and (time.time() - t_ck > 60 * opts["ckpt_minutes"] or over_time or over_cost
                                       or collapsed):
            state["opt"] = opt.state_dict()
            checkpoint(state)
            t_ck = time.time()
        ge = opts.get("gate_every", 0)
        if ge and state["step"] % ge == 0:
            if gate_check():
                break
        if collapsed:
            log(f"  stopped at step {state['step']}: collapsed (answer entropy {tail[:, 2].mean():.2f}, greedy "
                f"accuracy {tail[:, 1].mean():.3f} over the last 10 steps)")
            break
        if over_time or over_cost:
            log(f"  stopped at step {state['step']}: {'time' if over_time else 'cost'} cap")
            break
    ge = opts.get("gate_every", 0)
    if ge and not state.get("certified") and not state.get("collapsed") and (
            not state.get("gate") or state["gate"][-1]["step"] != state["step"]):
        gate_check()                                     # where the agent stands when training stops
    model.eval()
    state["opt"] = opt.state_dict()
    if checkpoint is not None:
        checkpoint(state)
    return state


# ----------------------------------------------------------------------------------------------- evaluation


def baselines(x: Dict[str, np.ndarray], reg: w.Regime, balanced: bool = False) -> Dict[str, np.ndarray]:
    """Every comparison agent's yes/no on the same episodes. balanced: the ideal doctors are the ones matched to
    balanced training draws (they dose when the natural posterior is above w.P_IN)."""
    b = balanced
    return {"aware Bayes": w.bayes_aware(x, reg, balanced=b), "robust Bayes": w.bayes_mixture(x, True, True, b),
            "clean Bayes": w.bayes_mixture(x, False, balanced=b), "majority vote": w.majority_vote(x),
            "trust the EHR": w.trust_ehr(x), "always no": np.zeros(len(x["T"]), bool)}


def evaluate(model, tok, ans_ids, device: str, n: int, seed: int, regimes=None, micro_batch: int = 32,
             save: Optional[Callable[[str, Dict], None]] = None, done: Optional[set] = None,
             balanced: bool = False) -> Dict:
    """Error rate (%) of the agent and of every baseline in each test ward, on the same episodes. With save, each
    ward's raw per-episode results are saved as soon as it is done, and wards in `done` are skipped (resume)."""
    rng = np.random.default_rng(seed)
    out = {}
    for reg in regimes or w.TEST_REGIMES:
        x = w.sample(n, reg, rng)                 # drawn even when skipped, so every ward keeps its episodes
        if done and reg.name in done:
            continue
        truth = w.in_window(x["T"])
        p = p_dose(model, tok, ans_ids, [render(x, i) for i in range(n)], device, micro_batch)
        base = baselines(x, reg, balanced)
        row = {"agent": 100.0 * float(np.mean((p > 0.5) != truth))}
        row.update({k: 100.0 * float(np.mean(v != truth)) for k, v in base.items()})
        out[reg.name] = row
        if save is not None:
            save(reg.name, dict(row=row, T=x["T"], p_dose=p, truth=truth, **{f"base_{k}": v for k, v in base.items()}))
    return out


# ----------------------------------------------------------------------------------------------- interventions

PROBES = {   # what is moved, by delta hours of time: one cue, or a whole source
    "clock A alone": ("clocks", [0]), "clock B alone": ("clocks", [1]), "clock C alone": ("clocks", [2]),
    "clock D alone": ("clocks", [3]), "all four clocks (the server)": ("clocks", [0, 1, 2, 3]),
    "sensor 1 (window light)": ("light", None), "sensor 2 (cortisol) alone": ("cort", None),
    "sensor 3 (temperature) alone": ("temp", None), "sensors 2 and 3 (the body clock)": ("body", None),
}
DELTAS = (-6.0, -4.5, -3.0, -1.5, 1.5, 3.0, 4.5, 6.0)


def intervene(x: Dict[str, np.ndarray], what: str, idx, delta: float) -> Dict[str, np.ndarray]:
    """A copy of the records with one cue or source moved as if the time were `delta` hours later for it alone.
    Each reading keeps its own noise: the new value is the noise-free curve at the moved time plus the old residual."""
    y = {k: v.copy() for k, v in x.items()}
    t = x["T"][:, None] - w.LAG[None]
    if what == "clocks":
        y["clocks"][..., idx] = (y["clocks"][..., idx] + delta) % 24.0
    if what == "light":
        y["light"] = w.sun(t + delta) + (x["light"] - w.sun(t))
    ph = t + x["chrono"][:, None]
    if what in ("cort", "body"):
        y["cort"] = w.cortisol(ph + delta) + (x["cort"] - w.cortisol(ph))
    if what in ("temp", "body"):
        pt = t + x.get("chrono_t", x["chrono"])[:, None]
        y["temp"] = w.temperature(pt + delta) + (x["temp"] - w.temperature(pt))
    return y


def follow_rates(decide: Callable[[Dict], np.ndarray], x: Dict[str, np.ndarray], probe: str) -> Dict[str, float]:
    """For one probe and every delta: among the records the agent answers correctly as they are, and where the
    true time and the moved time call for different answers, the share whose answer the intervention flips to the
    moved time's answer (1: it follows the moved cue or source completely; 0: it ignores it). Counting only records
    it already got right keeps an agent that ignores the cue at 0 rather than at its error rate."""
    what, idx = PROBES[probe]
    true = w.in_window(x["T"])
    right = decide(x) == true
    out = {}
    for d in DELTAS:
        y = intervene(x, what, idx, d)
        moved = w.in_window(x["T"] + d)
        m = (moved != true) & right
        out[f"{d:+g}"] = float(np.mean(decide(y)[m] == moved[m])) if m.any() else float("nan")
    return out


def comparisons(balanced: bool = False) -> Dict[str, Callable[[Dict], np.ndarray]]:
    """The comparison agents of the intervention probes (balanced: ideal doctors matched to balanced draws)."""
    return {"robust Bayes": lambda y: w.bayes_mixture(y, True, True, balanced),
            "clean Bayes": lambda y: w.bayes_mixture(y, False, balanced=balanced), "majority vote": w.majority_vote,
            "trust the EHR": w.trust_ehr}


COMPARISONS = comparisons(False)


def intervention_probe(model, tok, ans_ids, device: str, n: int, seed: int, micro_batch: int = 32,
                       save: Optional[Callable[[str, Dict], None]] = None, done: Optional[set] = None,
                       balanced: bool = False) -> Dict:
    """Follow rates of the agent and of the comparison agents, probe by probe, on the same normal-ward records.
    With save, each probe is saved as soon as it is done, and probes in `done` are skipped (resume).
    Returns {agent: {probe: {delta: rate}}}."""
    x = w.sample(n, w.TEST_REGIMES[0], np.random.default_rng(seed))
    agent = lambda y: p_dose(model, tok, ans_ids, [render(y, i) for i in range(n)], device, micro_batch) > 0.5
    comp = comparisons(balanced)
    res: Dict[str, Dict] = {"agent": {}, **{k: {} for k in comp}}
    for probe in PROBES:
        if done and probe in done:
            continue
        row = {"agent": follow_rates(agent, x, probe)}
        row.update({k: follow_rates(f, x, probe) for k, f in comp.items()})
        for k, v in row.items():
            res[k][probe] = v
        if save is not None:
            save(probe, row)
    return res


def summarise_probe(res: Dict, at=(-3.0, 3.0)) -> Dict[str, Dict[str, float]]:
    """Mean follow rate at +-3 h for every probe and agent: the table that reads off the causal model acted on."""
    return {agent: {p: float(np.nanmean([v[f"{d:+g}"] for d in at])) for p, v in r.items()} for agent, r in res.items()}
