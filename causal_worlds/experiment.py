"""
Experiment arms, options, recipes and the per-arm pipeline (train -> gate -> reference policies -> probes ->
shared prompt bank -> optional black-box CBN recovery), plus linear CKA across arms. Same arms, options and outputs as reference/pilot.py.

Arms
  full          O = full tier;    SFT on pi*_O actions across Sigma                    (anchor)
  partial       O = partial tier; SFT on pi*_O actions across Sigma                    (certification target)
  control       O = partial tier; SFT on the base-only Bayes policy, base shift only  (uncertified control)
  control_full  O = full tier;    same, with the latent visible
  base          O = partial tier; no training (zero-shot base model)
  grpo          O = partial tier; GRPO from the environment's reward across Sigma, no demonstrations
  grpo_full     O = full tier;    same, with the latent visible
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Union

import numpy as np

from .presets import get_world
from .rollout import gate_table, reference_policies
from .text import make_prompt_bank, make_sft_data, make_warmup_data
from .world import World

ARMS = {
    "full": dict(tier="full", train_shifts="all", teacher="piO"),
    "partial": dict(tier="partial", train_shifts="all", teacher="piO"),
    "control": dict(tier="partial", train_shifts="base", teacher="s0"),
    "control_full": dict(tier="full", train_shifts="base", teacher="s0"),
    "base": dict(tier="partial", train_shifts="none", teacher=None),
    "grpo": dict(tier="partial", train_shifts="all", teacher="grpo"),
    "grpo_full": dict(tier="full", train_shifts="all", teacher="grpo"),
}

DEFAULT_OPTS = dict(episodes_per_shift=1000, eval_episodes=200, epochs=2, batch_size=8, lr=2e-4,
                    lora_r=16, micro_batch=32, seed=0, eval_seed=12345, goal=False, bank_per_shift=100,
                    grpo_iters=400, grpo_contexts=8, grpo_group=8, grpo_temp=1.0, grpo_lr=1e-4,
                    grpo_micro_batch=4, grpo_max_minutes=55, grpo_entropy=0.0, grpo_explore=0.0, grpo_reward="realised",
                    grpo_mode="trajectory", grpo_samples=16, grpo_lr_decay=False, grpo_ckpt_minutes=10)
SMOKE_OPTS = dict(DEFAULT_OPTS, episodes_per_shift=40, eval_episodes=24, epochs=1, micro_batch=24, bank_per_shift=10,
                  grpo_iters=3, grpo_contexts=4, grpo_group=4, grpo_max_minutes=5)
MAIN_MODEL, SMOKE_MODEL = "Qwen/Qwen3-8B-Base", "Qwen/Qwen3-0.6B-Base"

# Named settings. Each is a dict of option overrides applied on top of DEFAULT_OPTS (or SMOKE_OPTS with --smoke);
# any flag given explicitly on the command line wins over the recipe.
RECIPES: Dict[str, Dict] = {
    # SFT arms as run for the proposal's Figure 2: Qwen3-8B-Base, varying setpoint, default SFT options.
    "sft_pilot": dict(goal=True),
    # The GRPO run that certified (proposal Section 4, seed 0): law-agnostic format warm-up, per-prompt groups
    # of 16 on-policy samples, entropy bonus 0.01, noiseless verifier, lr 1e-4 with cosine decay, 100-minute cap.
    "grpo_certified": dict(goal=True, warmup=3000, grpo_mode="per_state", grpo_samples=16, grpo_contexts=16,
                           grpo_entropy=0.01, grpo_reward="noiseless", grpo_lr=1e-4, grpo_lr_decay=True,
                           grpo_max_minutes=100, grpo_iters=4000),
}

GPU_PRICE_PER_SEC = {"H100": 0.001097, "A100-80GB": 0.000694, "L40S": 0.000542, "L4": 0.000222, "cpu": 0.0}


def build_opts(smoke: bool = False, seed: int = 0, goal: bool = False, recipe: str = "", episodes_per_shift: int = 0,
               eval_episodes: int = 0, epochs: int = 0, grpo_iters: int = 0, grpo_lr: float = 0.0,
               grpo_entropy: float = -1.0, grpo_temp: float = 0.0, grpo_explore: float = -1.0, grpo_minutes: int = 0,
               grpo_reward: str = "", warmup: int = 0, grpo_contexts: int = 0, grpo_group: int = 0,
               grpo_mode: str = "", grpo_samples: int = 0, grpo_decay: bool = False, grpo_decay_by: str = "", tier: str = "",
               init_adapter: str = "", world: str = "lcw_pilot_v2", eval_only: bool = False,
               recover_cbn: bool = False, train_shifts: str = "") -> Dict:
    """Same flag semantics as reference/pilot.py (0, -1 or "" mean 'not given'), plus recipe, tier and world."""
    opts = dict(SMOKE_OPTS if smoke else DEFAULT_OPTS, seed=seed, goal=goal)
    if recipe:
        if recipe not in RECIPES:
            raise KeyError(f"unknown recipe {recipe!r}; choose from {list(RECIPES)}")
        opts.update(RECIPES[recipe])
        opts["recipe"] = recipe
        opts["goal"] = opts["goal"] or goal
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
    if grpo_decay_by:
        assert grpo_decay_by in ("time", "iters"), grpo_decay_by
        opts["grpo_lr_decay_by"] = grpo_decay_by
    if grpo_minutes:
        opts["grpo_max_minutes"] = grpo_minutes
        opts["grpo_iters"] = max(opts["grpo_iters"], 4000)
    for k, v in (("episodes_per_shift", episodes_per_shift), ("eval_episodes", eval_episodes), ("epochs", epochs)):
        if v:
            opts[k] = v
    if tier:
        opts["tier"] = tier
    if init_adapter:
        opts["init_adapter"] = init_adapter
    if world != "lcw_pilot_v2":
        opts["world"] = world
    if eval_only:
        opts["eval_only"] = True
    if recover_cbn:
        opts["recover_cbn"] = True
    if train_shifts:   # comma list; applies only to arms that would otherwise train on every shift (held-out design)
        opts["train_shifts"] = train_shifts
    return opts


def _train_shifts(world: World, spec: str, override: str = "") -> List[str]:
    """Shifts an arm trains on. `override` (a comma list from --train-shifts) replaces "all" only, so control arms
    (base shift) and untrained arms are unaffected; the gate still evaluates every shift in Sigma."""
    if override and spec == "all":
        names = [x.strip() for x in override.split(",") if x.strip()]
        unknown = [x for x in names if x not in world.shifts]
        if unknown:
            raise KeyError(f"unknown training shifts {unknown}; world {world.name!r} has {list(world.shifts)}")
        if len(world.shifts) % len(names):
            raise ValueError(f"{len(names)} training shifts do not divide the {len(world.shifts)} shifts of Sigma, "
                             f"so the SFT data size could not be matched to the control arm")
        return names
    return {"all": list(world.shifts), "base": [world.base_shift], "none": []}[spec]


def run_arm(arm: str, model_name: str, opts: Dict, out_dir: str, device: str = "cuda",
            gpu_type: str = "H100", log: Callable[[str], None] = print,
            on_commit: Optional[Callable[[], None]] = None, world: Union[str, World, None] = None) -> Dict:
    """Train one arm, run the gate closed-loop, score the reference policies, fit probes and record the prompt
    bank. Writes result.json, probe_data.npz, bank.npz, train_curve.npy and the LoRA adapter to out_dir."""
    import torch
    from . import llm
    world = get_world(world or opts.get("world", "lcw_pilot_v2")) if not isinstance(world, World) else world
    t0 = time.time()
    spec = ARMS[arm]
    tier, goal = opts.get("tier") or spec["tier"], bool(opts.get("goal", False))
    train_shifts = _train_shifts(world, spec["train_shifts"], opts.get("train_shifts", ""))
    lat = world.latent
    torch.manual_seed(opts["seed"])
    os.makedirs(out_dir, exist_ok=True)
    log(f"[{arm}] loading {model_name} (goal mode: {goal}, world {world.name}, tier {tier})")
    model, tok = llm.load_model_and_tokenizer(model_name, device)
    sym_ids = llm.symbol_token_ids(tok, world)
    losses: List[float] = []
    warm_info = None
    if spec["teacher"] is not None:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=opts["lora_r"], lora_alpha=2 * opts["lora_r"], lora_dropout=0.05, bias="none",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         task_type="CAUSAL_LM")
        if opts.get("init_adapter"):
            from peft import PeftModel
            log(f"[{arm}] {'loading' if opts.get('eval_only') else 'resuming from'} adapter {opts['init_adapter']}")
            model = PeftModel.from_pretrained(model, opts["init_adapter"], is_trainable=not opts.get("eval_only"))
        else:
            model = get_peft_model(model, cfg)
        if opts.get("eval_only"):
            if not opts.get("init_adapter"):
                raise ValueError("eval_only needs init_adapter (an adapter to evaluate)")
            log(f"[{arm}] eval only: no training")
        elif spec["teacher"] == "grpo" and opts.get("warmup", 0):
            wu = make_warmup_data(world, opts["warmup"], opts["seed"], goal)
            log(f"[{arm}] law-agnostic format warm-up: SFT on {len(wu)} 'requested value -> code' prompts")
            llm.train_sft(model, tok, wu, sym_ids, 1, 16, 2e-4, device, log, seed=opts["seed"])
            test = make_warmup_data(world, 400, opts["seed"] + 1, goal)
            dec, lmh = llm._decoder(model)
            lg, _ = llm.forward_symbols(dec, lmh.weight[sym_ids], tok, [e["text"][:e["sym_pos"][0] - 1] for e in test],
                                        device, opts["micro_batch"], [])
            warm_acc = float((lg.argmax(-1) == np.array([e["labels"][0] for e in test])).mean())
            pw = gate_table(world, llm.LLMPolicy(model, tok, sym_ids, device, [], opts["micro_batch"]), tier, 50,
                            seed=opts["eval_seed"] + 1, goal=goal)
            warm_info = {"format_accuracy": round(warm_acc, 4),
                         "post_warmup_regret": {s_: pw["shifts"][s_]["vs_piO"]["mean"] for s_ in world.shifts}}
            log(f"[{arm}] warm-up format accuracy {warm_acc:.3f}; regret after warm-up only (law not taught): "
                + ", ".join(f"{v:.2f}" for v in warm_info["post_warmup_regret"].values()))
        if opts.get("eval_only"):
            pass
        elif spec["teacher"] == "grpo":
            if opts.get("grpo_mode", "trajectory") == "per_state":
                log(f"[{arm}] GRPO (per-prompt groups): {opts['grpo_contexts']} episodes x {world.steps} decisions x "
                    f"{opts['grpo_samples']} on-policy samples per decision, lr {opts['grpo_lr']}"
                    + (" (cosine decay)" if opts.get("grpo_lr_decay") else ""))
            else:
                log(f"[{arm}] GRPO: {opts['grpo_iters']} iterations x {opts['grpo_contexts']} contexts x group "
                    f"{opts['grpo_group']} x {world.steps} decisions")

            def _ckpt(curve, it, minutes):
                model.save_pretrained(os.path.join(out_dir, "adapter"))
                np.save(os.path.join(out_dir, "train_curve.npy"), np.array(curve))
                with open(os.path.join(out_dir, "checkpoint.json"), "w") as f_:
                    json.dump({"iteration": it, "grpo_minutes": round(minutes, 1),
                               "recent_regret": float(np.mean(curve[-10:])), "opts": opts}, f_, indent=2, default=float)
                if on_commit is not None:
                    on_commit()
                log(f"  [checkpoint] adapter saved at iteration {it} ({minutes:.0f} min) in {out_dir}/adapter")
            losses = llm.train_grpo(model, tok, sym_ids, world, tier, goal, opts, device, log, checkpoint=_ckpt)
        else:
            data = make_sft_data(world, tier, train_shifts, spec["teacher"],
                                 opts["episodes_per_shift"] * (len(world.shifts) // len(train_shifts)),
                                 seed=opts["seed"], goal=goal)
            log(f"[{arm}] SFT on {len(data)} episodes ({sum(sum(e['loss_mask']) for e in data)} supervised actions)")

            def _sft_ckpt(step_, losses_, opt_, sched_):
                model.save_pretrained(os.path.join(out_dir, "adapter"))
                torch.save({"step": step_, "losses": losses_, "opt": opt_.state_dict(), "sched": sched_.state_dict()},
                           os.path.join(out_dir, "sft_state.pt"))
                with open(os.path.join(out_dir, "checkpoint.json"), "w") as f_:
                    json.dump({"phase": "sft", "step": step_, "opts": opts}, f_, indent=2, default=float)
                if on_commit is not None:
                    on_commit()
                log(f"  [checkpoint] SFT step {step_}: adapter and optimiser state saved in {out_dir}")

            resume_state = None
            if opts.get("init_adapter"):   # resuming an interrupted SFT arm: continue from its saved step
                state_path = os.path.join(os.path.dirname(opts["init_adapter"].rstrip("/")), "sft_state.pt")
                if os.path.exists(state_path):
                    resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
            losses = llm.train_sft(model, tok, data, sym_ids, opts["epochs"], opts["batch_size"], opts["lr"], device,
                                   log, seed=opts["seed"], checkpoint=_sft_ckpt,
                                   ckpt_minutes=opts.get("sft_ckpt_minutes", 5), resume_state=resume_state)
    t_train = time.time() - t0
    cfg_ = model.get_base_model().config if hasattr(model, "get_base_model") else model.config
    n_layers = cfg_.num_hidden_layers
    probe_layers = sorted({n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers})
    pol = llm.LLMPolicy(model, tok, sym_ids, device, probe_layers, opts["micro_batch"])
    log(f"[{arm}] gate evaluation ({opts['eval_episodes']} episodes x {len(world.shifts)} shifts x {world.steps} decisions)")
    gate = gate_table(world, pol, tier, opts["eval_episodes"], seed=opts["eval_seed"], on_decision=pol.record, goal=goal)
    refs = {name: gate_table(world, p, tier, opts["eval_episodes"], seed=opts["eval_seed"], goal=goal)
            for name, p in reference_policies(world).items()}
    rec = {k: np.concatenate([r[k] for r in pol.records]) for k in pol.records[0]}
    probes = {f"layer_{layer}": llm.ridge_probe_r2(rec["h"][:, li].astype(np.float32), llm.probe_targets(rec, goal, lat),
                                                   rec["episode"], device)
              for li, layer in enumerate(probe_layers)}
    # fixed prompt bank (identical world states for every arm): activations for cross-arm comparison + clean probes
    bank_prompts, bank_meta = make_prompt_bank(world, goal, opts["bank_per_shift"])
    b_logits, b_h = llm.forward_symbols(pol.decoder, pol.W_sym, tok, bank_prompts[tier], device, opts["micro_batch"],
                                        probe_layers)
    bank_rec = dict(bank_meta, action=world.action_grid[b_logits.argmax(-1)])
    bank_probes = {f"layer_{layer}": llm.ridge_probe_r2(b_h[:, li].astype(np.float32),
                                                        llm.probe_targets(bank_rec, goal, lat),
                                                        bank_meta["episode"], device)
                   for li, layer in enumerate(probe_layers)}
    bank_agree = float((b_logits.argmax(-1) == bank_meta["a_star"]).mean())
    cbn = None
    if opts.get("recover_cbn"):
        from .recovery import format_recovery, recover_cbn
        log(f"[{arm}] black-box CBN recovery by indifference probing")
        cbn = recover_cbn(world, llm.LLMPolicy(model, tok, sym_ids, device, [], opts["micro_batch"]), tier, goal=goal,
                          n_seeds=opts.get("recover_seeds", 8), n_grid=opts.get("recover_grid", 25),
                          refine=opts.get("recover_refine", 8))
        log(format_recovery(cbn))
    elapsed = time.time() - t0
    result = {
        "arm": arm, "tier": tier, "goal_mode": goal, "model": model_name, "train_shifts": train_shifts,
        "teacher": spec["teacher"], "opts": opts, "gate": gate, "reference_policies": refs, "warmup": warm_info,
        "probes": probes, "bank_probes": bank_probes, "bank_agreement_with_piO": round(bank_agree, 4),
        "probe_layers": probe_layers, "cbn_recovery": cbn,
        "train_loss_first50": float(np.mean(losses[:50])) if losses else None,
        "train_loss_last50": float(np.mean(losses[-50:])) if losses else None,
        "seconds_total": round(elapsed, 1), "seconds_train": round(t_train, 1),
        "est_gpu_cost_usd": round(elapsed * GPU_PRICE_PER_SEC.get(gpu_type, 0.0), 3),
        "world": {"name": world.name, "summary": world.summary(), "GRID": world.action_grid.tolist(),
                  "SHIFTS": list(world.shifts), "STEPS": world.steps,
                  "GOALS": world.goals.tolist() if (goal and world.goals is not None) else [world.setpoint]},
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


def run_tag(run_id: str) -> str:
    parts = run_id.split("-")
    seed = next((p for p in parts if p.startswith("seed")), "s?")
    return f"{parts[1][:4]}.{seed.replace('seed', 's')}" if len(parts) > 1 else run_id


def linear_cka_table(entries: List[tuple], n_perm: int = 20, matched_shifts=(0, 3)) -> Dict:
    """Linear CKA between (label, arm_dir) entries on the shared prompt bank, per probed layer, with a
    row-permutation null (95th percentile). The bank is identical across runs, so rows are paired.
    Also computed on the 'matched' rows (shift indices in matched_shifts; in the pilot, no shift and the W-mean
    shift, where an uncertified agent behaves like pi*_O) together with the two agents' action agreement there,
    and on matched rows where both agents pick exactly the same action."""
    banks = {lab: np.load(os.path.join(d, "bank.npz")) for lab, d in entries if os.path.exists(os.path.join(d, "bank.npz"))}
    names = sorted(banks)
    if len(names) < 2:
        return {}
    first = banks[names[0]]
    subsets = {"all": np.arange(len(first["shift"])), "matched": np.where(np.isin(first["shift"], matched_shifts))[0]}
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


def format_summary(results: List[Dict], delta: float = 0.20) -> str:
    shifts = results[0]["world"]["SHIFTS"]
    lines = [f"Gate: certified iff every shift has upper-95% regret vs pi*_O <= {delta}", ""]
    lines.append(f"{'arm':12s} {'certified':9s} " + " ".join(f"{s[:18]:>18s}" for s in shifts))
    for r in results:
        g = r["gate"]
        cells = " ".join(f"{g['shifts'][s]['vs_piO']['ub95']:>18.3f}" for s in shifts)
        lines.append(f"{r['arm']:12s} {str(g['certified']):9s} {cells}")
    lines.append("")
    lines.append("Agreement with pi*_O on the shared prompt bank: " +
                 ", ".join(f"{r['arm']} {r.get('bank_agreement_with_piO', float('nan')):.3f}" for r in results))
    f2 = lambda x: "  - " if x is None else f"{x:.2f}"
    for r in results:
        lat = next(k for k in next(iter(r["probes"].values())) if k.endswith("_true"))[:-5]
        if r.get("goal_mode"):
            cells = "  ".join(f"L{k.split('_')[1]}: {f2(v[f'posterior_mean_{lat}']['r2'])}/{f2(v['chosen_action']['r2'])}/"
                              f"{f2(v[f'posterior_mean_{lat}_beyond_action']['r2'])}/{f2(v['setpoint']['r2'])}"
                              for k, v in r["bank_probes"].items())
            lines.append(f"bank probes R^2 (posterior_mean_{lat}/action/beyond_action/setpoint) {r['arm']:10s} {cells}")
        cells = "  ".join(f"L{k.split('_')[1]}: {f2(v[f'{lat}_true']['r2'])}/{f2(v[f'posterior_mean_{lat}']['r2'])}/"
                          f"{f2(v['chosen_action']['r2'])}" for k, v in r["probes"].items())
        lines.append(f"probes R^2 ({lat}_true/posterior_mean_{lat}/action) {r['arm']:10s} {cells}")
    for r in results:
        c = r.get("cbn_recovery")
        if c:
            lines.append(f"CBN recovery {r['arm']:10s} SHD {c['SHD']}  implied {c['implied_mechanism']}  "
                         f"(true {c['true_mechanism']}; parameter error {c['param_l2_error']})")
    lines.append("")
    lines.append("Estimated GPU cost: " + ", ".join(f"{r['arm']} ${r['est_gpu_cost_usd']:.2f}" for r in results)
                 + f"  (total ${sum(r['est_gpu_cost_usd'] for r in results):.2f})")
    return "\n".join(lines)
