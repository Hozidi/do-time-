"""
LLM agents: restricted action logits, SFT (behaviour cloning of pi*_O), GRPO from the environment's reward,
and residual-stream probes. torch, transformers and peft are imported lazily so the numpy core runs anywhere.

Both training routes read the action distribution the same way: the decoder's final hidden state at the decision
position, multiplied by the (frozen) unembedding rows of the action-letter tokens. Training and evaluation
prompts are tokenised identically (checked at the start of SFT).
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .rollout import Rollout, expected_regret
from .text import episode_obs, goal_of, render, symbols
from .world import World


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


def symbol_token_ids(tok, world: World) -> List[int]:
    ids = []
    for s in symbols(world):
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
              device: str, log: Callable[[str], None], seed: int = 0, checkpoint: Optional[Callable] = None,
              ckpt_minutes: float = 5.0, resume_state: Optional[Dict] = None) -> List[float]:
    """Cross-entropy on the teacher's action at every unmasked decision, restricted to the action tokens.

    checkpoint(step, losses, opt, sched) is called every `ckpt_minutes` of wall-clock time and at the end, so an
    interrupted run can continue. resume_state (step, losses, opt, sched state dicts, as saved by the checkpoint)
    continues exactly: the same seeded batch order is replayed without computing the first `step` batches."""
    import torch
    import torch.nn.functional as Fnn
    enc = [encode_example(tok, ex, sym_ids) for ex in data]
    for ex, e in list(zip(data, enc))[:20]:
        check_prompt_consistency(tok, ex, e)
    decoder, lm_head = _decoder(model)
    W_sym = lm_head.weight[sym_ids]                       # (n_actions, H), frozen
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = epochs * math.ceil(len(enc) / batch_size)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng(seed)
    losses, step = [], 0
    skip = 0
    if resume_state is not None:
        opt.load_state_dict(resume_state["opt"])
        sched.load_state_dict(resume_state["sched"])
        losses, skip = list(resume_state["losses"]), int(resume_state["step"])
        log(f"  resuming SFT at step {skip}/{total}")
    t_ckpt = time.time()
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(enc))
        for b0 in range(0, len(order), batch_size):
            batch = [enc[i] for i in order[b0:b0 + batch_size]]
            if skip and step < skip:   # replay the seeded order without training until the checkpointed step
                if any(e["targets"] for e in batch):
                    step += 1
                continue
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
            if checkpoint is not None and (time.time() - t_ckpt > 60 * ckpt_minutes):
                checkpoint(step, losses, opt, sched)
                t_ckpt = time.time()
    model.eval()
    if checkpoint is not None:
        checkpoint(step, losses, opt, sched)
    return losses


def forward_symbols(decoder, W_sym, tok, prompts: List[str], device: str, mb: int, probe_layers: List[int],
                    grad: bool = False):
    """Left-padded forward pass; returns logits over the action tokens at the last position and (optionally)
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


def _prompts(r: Rollout) -> List[str]:
    return [render(r.world, episode_obs(r, i, r.k), [int(a[i]) for a in r.actions], r.tier, goal_value=goal_of(r, i))[0]
            for i in range(r.n)]


class LLMPolicy:
    """Greedy action from restricted logits over the action tokens; optionally records hidden states."""

    def __init__(self, model, tok, sym_ids, device, probe_layers: List[int], micro_batch: int = 32):
        self.model, self.tok, self.device = model, tok, device
        self.decoder, lm_head = _decoder(model)
        self.W_sym = lm_head.weight[sym_ids]
        self.probe_layers, self.mb = probe_layers, micro_batch
        self.records: List[Dict] = []
        self._last_feats = None

    def __call__(self, r: Rollout) -> np.ndarray:
        logits, self._last_feats = forward_symbols(self.decoder, self.W_sym, self.tok, _prompts(r), self.device,
                                                   self.mb, self.probe_layers)
        return logits.argmax(-1)

    def record(self, r: Rollout, a: np.ndarray):
        if self._last_feats is None:
            return
        w, lat = r.world, r.world.latent
        sidx = list(w.shifts).index(r.shift)
        self.records.append({"h": self._last_feats, lat: r.obs[-1][lat].copy(), "mu_O": r.mu_O(),
                             "goal": r.env.ystar.copy(), "mu_known": r.mu_known(), "action": w.action_grid[a].copy(),
                             "t": np.full(r.n, r.k), "shift": np.full(r.n, sidx),
                             "episode": np.arange(r.n) + 10000 * sidx,
                             **{f"obs_{k}": np.asarray(r.obs[-1][k], float).copy() for k in w.tiers[r.tier]
                                if k not in w.action_nodes and k != w.target}})


def train_grpo(model, tok, sym_ids, world: World, tier: str, goal: bool, opts: Dict, device: str, log,
               checkpoint: Optional[Callable] = None) -> List[float]:
    """GRPO on the environment's own reward -(Y - y*)^2.

    grpo_mode="trajectory": each context (world + noise) is replayed for a group of G sampled action sequences
    (common random numbers); advantages are group-normalised per decision step.
    grpo_mode="per_state": per-prompt groups, as in GRPO for LLMs (see _grpo_collect_per_state).
    One on-policy gradient step per iteration (no ratio clipping needed). Returns the greedy-policy regret curve.
    """
    import torch
    decoder, lm_head = _decoder(model)
    W_sym = lm_head.weight[sym_ids]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=opts["grpo_lr"], weight_decay=0.0)
    rng = np.random.default_rng(opts["seed"] + 999)
    B, G, temp, mbg = opts["grpo_contexts"], opts["grpo_group"], opts["grpo_temp"], opts["grpo_micro_batch"]
    nA = len(world.action_grid)
    curve, t0 = [], time.time()
    last_ckpt = t0
    per_state = opts.get("grpo_mode", "trajectory") == "per_state"
    K = int(opts.get("grpo_samples", 16))
    noiseless = opts.get("grpo_reward", "realised") == "noiseless"
    single_white = _single_white_target(world)
    for it in range(opts["grpo_iters"]):
        if opts.get("grpo_lr_decay", False):     # cosine to 10% over the time budget (the cap is what ends training)
            if opts.get("grpo_lr_decay_by", "time") == "iters":   # reproducible variant: decay over iterations
                frac = it / max(1, opts["grpo_iters"] - 1)
            else:                                                 # as in the pilot: wall-clock, so not bit-reproducible
                frac = min(1.0, (time.time() - t0) / (opts["grpo_max_minutes"] * 60))
            for g_ in opt.param_groups:
                g_["lr"] = opts["grpo_lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))
        pool = [x.strip() for x in opts["train_shifts"].split(",")] if opts.get("train_shifts") else list(world.shifts)
        shifts = rng.choice(pool, B)
        samples, regs, ents = [], [], []
        model.eval()
        if per_state:
            _grpo_collect_per_state(world, (tier, goal, shifts, rng, K, temp), decoder, W_sym, tok, device, opts,
                                    samples, regs, ents)
        for s in (sorted(set(shifts)) if not per_state else []):
            nctx = int((shifts == s).sum())
            r = Rollout(world, tier, s, nctx, int(rng.integers(1 << 30)), goal, repeat=G)
            for k in range(world.steps):
                prompts = _prompts(r)
                logits, _ = forward_symbols(decoder, W_sym, tok, prompts, device, opts["micro_batch"], [])
                z = logits.astype(np.float64) / temp
                p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                ents.append(float(-(p * np.log(p + 1e-12)).sum(1).mean()))
                eps_x = opts.get("grpo_explore", 0.0)        # exploration floor: mix in a uniform policy
                q = (1 - eps_x) * p + eps_x / nA
                a = np.array([rng.choice(nA, p=qi / qi.sum()) for qi in q])
                Y = r.env.peek_target(world.action_grid[a], k + 1)           # what env.step will produce
                if noiseless:   # outcome without the white noise on the target: same pi*_O, far lower variance
                    Y = Y - _white_target_part(r, k + 1) if single_white else \
                        r.env.peek_target(world.action_grid[a], k + 1, white=False)
                reward = -(Y - r.env.ystar) ** 2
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
            if per_state:      # c[1] is a weight vector: sum_j A_j onehot(a_j) / K over the K sampled codes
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
                f"policy entropy {np.mean(ents):.2f} nats (max {np.log(nA):.2f})  ({(time.time() - t0) / 60:.1f} min)")
        if checkpoint is not None and time.time() - last_ckpt > opts.get("grpo_ckpt_minutes", 10) * 60:
            checkpoint(curve, it + 1, (time.time() - t0) / 60)     # adapter + curve saved, survives a cancel
            last_ckpt = time.time()
        if time.time() - t0 > opts["grpo_max_minutes"] * 60:
            log(f"  grpo stopped at the {opts['grpo_max_minutes']}-minute cap after {it + 1} iterations")
            break
    model.eval()
    return curve


def _single_white_target(world: World) -> bool:
    """True when the target's white noise is exactly one exogenous term with weight 1 in every shift (the pilot)."""
    if not world.is_linear_gaussian():
        return False
    for s in world.shifts:
        a = world.reduced_form(s).alpha[world.target]
        white = [i for i, e in enumerate(world.exogenous) if e.white and a[i] != 0]
        if len(white) != 1 or a[white[0]] != 1.0:
            return False
    return True


def _white_target_part(r: Rollout, t: int) -> np.ndarray:
    a = r.world.reduced_form(r.shift).alpha[r.world.target]
    i = next(i for i, e in enumerate(r.world.exogenous) if e.white and a[i] != 0)
    return r.env.U[r.world.exogenous[i].name][:, t]


def _grpo_collect_per_state(world: World, r_args, decoder, W_sym, tok, device, opts, samples, regs, ents):
    """Per-prompt groups, as in GRPO for LLMs: at every decision the policy is sampled K times on-policy (no
    exploration floor, so no off-policy gradient), each sampled code is scored by the environment's verifier, and
    the advantage is a leave-one-out baseline over the K samples. Advantages are divided by ONE batch-wide scale,
    so the update stays an unbiased estimate of grad E[reward] up to a positive constant (the fixed point is
    pi*_O). The episode continues with the first sample. In the pilot world what the agent learns about W does not
    depend on the action (T + C = 2W + u), so per-decision credit is exact there; in worlds where actions change
    what can be learned, per-decision credit ignores that information value."""
    tier, goal, shifts, rng, K, temp = r_args
    grid = world.action_grid
    pending = []
    for s in sorted(set(shifts)):
        nctx = int((shifts == s).sum())
        r = Rollout(world, tier, s, nctx, int(rng.integers(1 << 30)), goal, repeat=1)
        sd = r.env.white_target_sd() if world.is_linear_gaussian() else None
        for k in range(world.steps):
            prompts = _prompts(r)
            logits, _ = forward_symbols(decoder, W_sym, tok, prompts, device, opts["micro_batch"], [])
            z = logits.astype(np.float64) / temp
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            ents.append(float(-(p * np.log(p + 1e-12)).sum(1).mean()))
            regs.append(expected_regret(r, p.argmax(1), r.a_star()).mean())
            cdf = np.cumsum(p, 1); cdf[:, -1] = 1.0
            A = (rng.random((r.n, K))[:, :, None] > cdf[:, None, :]).sum(2)          # (n, K) on-policy codes
            Y = r.env.peek_target(grid[A], k + 1, white=False)
            if opts.get("grpo_reward", "realised") != "noiseless":
                Y = Y + rng.normal(0.0, sd, Y.shape)                               # one verifier draw per sample
            reward = -(Y - r.env.ystar[:, None]) ** 2
            adv = (reward - reward.mean(1, keepdims=True)) * K / (K - 1)
            pending += [(pr, ai, ad) for pr, ai, ad in zip(prompts, A, adv)]
            r.step(A[:, 0])
    scale = float(np.std(np.concatenate([x[2] for x in pending]))) + 1e-6
    for pr, ai, ad in pending:
        wv = np.zeros(len(grid))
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


def probe_targets(rec: Dict[str, np.ndarray], goal: bool, latent: str = "W") -> Dict[str, np.ndarray]:
    t = {f"{latent}_true": rec[latent], f"posterior_mean_{latent}": rec["mu_O"], "chosen_action": rec["action"]}
    if goal:   # belief vs plan: what the residual stream holds about E[latent|h] beyond the action it is about to take
        A = np.column_stack([rec["action"], np.ones(len(rec["action"]))])
        t[f"posterior_mean_{latent}_beyond_action"] = rec["mu_O"] - A @ np.linalg.lstsq(A, rec["mu_O"], rcond=None)[0]
        t["setpoint"] = rec["goal"]
    return t
