"""
Command line.

  python -m causal_worlds describe   [--world lcw_pilot_v2]
  python -m causal_worlds references [--world ...] [--tier partial] [--episodes 200] [--goal]
  python -m causal_worlds draw       [--world ...] [--tier partial] [--out world.png]
  python -m causal_worlds recover    [--world ...] [--tier partial]   (CBN recovery on the reference policies)
  python -m causal_worlds train      --arms partial,grpo [--recipe grpo_certified] [pilot.py flags] --device cuda
  python -m causal_worlds cka        --runs runs/RUN_A,runs/RUN_B

`train` accepts the same flags as `modal run reference/pilot.py` (--smoke, --arms, --seed, --goal, --model,
--episodes-per-shift, --eval-episodes, --epochs, --warmup, --grpo-*), plus --world, --recipe, --tier, --device,
--out and --init-adapter. It runs the arms one after another on the local machine.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .experiment import ARMS, MAIN_MODEL, RECIPES, SMOKE_MODEL, build_opts, format_summary, linear_cka_table, run_tag
from .presets import PRESETS, get_world
from .rollout import gate_table, reference_policies


def _add_train_flags(p: argparse.ArgumentParser):
    p.add_argument("--arms", default="full,partial,control,base", help=f"comma-separated, from {list(ARMS)}")
    p.add_argument("--recipe", default="", help=f"named settings: {list(RECIPES)}")
    p.add_argument("--smoke", action="store_true", help="tiny settings and Qwen3-0.6B-Base, for a quick end-to-end check")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--goal", action="store_true", help="varying setpoint y* per episode")
    p.add_argument("--model", default="", help=f"default {MAIN_MODEL} ({SMOKE_MODEL} with --smoke)")
    p.add_argument("--tier", default="", help="override the observability tier of every listed arm")
    p.add_argument("--init-adapter", default="", help="resume from a saved LoRA adapter directory")
    for name, typ, dflt in (("episodes-per-shift", int, 0), ("eval-episodes", int, 0), ("epochs", int, 0),
                            ("grpo-iters", int, 0), ("grpo-lr", float, 0.0), ("grpo-entropy", float, -1.0),
                            ("grpo-temp", float, 0.0), ("grpo-explore", float, -1.0), ("grpo-minutes", int, 0),
                            ("grpo-reward", str, ""), ("warmup", int, 0), ("grpo-contexts", int, 0),
                            ("grpo-group", int, 0), ("grpo-mode", str, ""), ("grpo-samples", int, 0)):
        p.add_argument(f"--{name}", type=typ, default=dflt)
    p.add_argument("--grpo-decay", action="store_true", help="cosine learning-rate decay over the GRPO time budget")
    p.add_argument("--grpo-decay-by", default="", help="'time' (default, as in the pilot) or 'iters' (reproducible)")
    p.add_argument("--eval-only", action="store_true", help="with --init-adapter: evaluate a trained adapter, no training")
    p.add_argument("--recover-cbn", action="store_true", help="after the gate, recover the CBN from the agent's behaviour")
    p.add_argument("--train-shifts", default="", help="comma list of shifts for arms that train on all of Sigma "
                                                      "(held-out design); control arms keep the base shift")


def opts_from_args(a) -> dict:
    return build_opts(smoke=a.smoke, seed=a.seed, goal=a.goal, recipe=a.recipe, episodes_per_shift=a.episodes_per_shift,
                      eval_episodes=a.eval_episodes, epochs=a.epochs, grpo_iters=a.grpo_iters, grpo_lr=a.grpo_lr,
                      grpo_entropy=a.grpo_entropy, grpo_temp=a.grpo_temp, grpo_explore=a.grpo_explore,
                      grpo_minutes=a.grpo_minutes, grpo_reward=a.grpo_reward, warmup=a.warmup,
                      grpo_contexts=a.grpo_contexts, grpo_group=a.grpo_group, grpo_mode=a.grpo_mode,
                      grpo_samples=a.grpo_samples, grpo_decay=a.grpo_decay, grpo_decay_by=a.grpo_decay_by, tier=a.tier,
                      init_adapter=a.init_adapter, world=a.world, eval_only=a.eval_only, recover_cbn=a.recover_cbn,
                      train_shifts=a.train_shifts)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="causal_worlds", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("describe", "references", "draw", "recover", "train", "cka"):
        sp = sub.add_parser(name)
        sp.add_argument("--world", default="lcw_pilot_v2", help=f"preset {list(PRESETS)} or file.py:function")
        if name in ("references", "draw", "recover"):
            sp.add_argument("--tier", default="partial")
        if name == "recover":
            sp.add_argument("--no-goal", action="store_true", help="agents trained with a fixed setpoint")
        if name == "references":
            sp.add_argument("--episodes", type=int, default=200)
            sp.add_argument("--seed", type=int, default=12345)
            sp.add_argument("--goal", action="store_true")
        if name == "draw":
            sp.add_argument("--out", default="world.png")
        if name == "train":
            _add_train_flags(sp)
            sp.add_argument("--device", default="cuda")
            sp.add_argument("--out", default="runs")
        if name == "cka":
            sp.add_argument("--runs", required=True, help="comma-separated run directories")
    a = ap.parse_args(argv)
    world = get_world(a.world)

    if a.cmd == "describe":
        print(world.summary())
    elif a.cmd == "references":
        print(f"Reference policies on {world.name}, tier {a.tier}, {a.episodes} episodes per shift "
              f"(upper 95% bound on per-decision regret vs pi*_O; gate at 0.20)")
        for name, pol in reference_policies(world).items():
            g = gate_table(world, pol, a.tier, a.episodes, a.seed, goal=a.goal)
            cells = "  ".join(f"{s}: {r['vs_piO']['ub95']:.3f}" for s, r in g["shifts"].items())
            print(f"  {name:36s} certified={str(g['certified']):5s}  {cells}")
    elif a.cmd == "recover":
        from .recovery import format_recovery, recover_cbn
        print(f"Black-box CBN recovery on {world.name}, tier {a.tier}: the target's mechanism and ancestors, read off "
              f"each policy's indifference points under interventions")
        for name, pol in reference_policies(world).items():
            if name == "shift-known Bayes":   # probes run in the base world, where it is the base-only agent again
                continue
            print(f"\n{name}")
            print(format_recovery(recover_cbn(world, pol, a.tier, goal=not a.no_goal)))
    elif a.cmd == "draw":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .studio import draw_world
        ax = draw_world(world, tier=a.tier)
        ax.figure.savefig(a.out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"wrote {a.out}")
    elif a.cmd == "train":
        from .experiment import run_arm
        opts = opts_from_args(a)
        model_name = a.model or (SMOKE_MODEL if a.smoke else MAIN_MODEL)
        arms = [x.strip() for x in a.arms.split(",") if x.strip()]
        for x in arms:
            assert x in ARMS, f"unknown arm {x}; choose from {list(ARMS)}"
        run_id = (time.strftime("%Y%m%d-%H%M%S") + ("-smoke" if a.smoke else f"-seed{a.seed}")
                  + ("-goal" if opts["goal"] else "") + (f"-{a.model.split('/')[-1]}" if a.model else ""))
        print(f"run {run_id}: {model_name}, world {world.name}, arms {arms}, opts {opts}")
        results = []
        for x in arms:
            results.append(run_arm(x, model_name, opts, os.path.join(a.out, run_id, x), device=a.device,
                                   gpu_type="cpu" if a.device == "cpu" else "H100", world=world))
        print("\n" + format_summary(results))
        if len(results) > 1:
            cka = linear_cka_table([(f"{x}@{run_tag(run_id)}", os.path.join(a.out, run_id, x)) for x in arms])
            with open(os.path.join(a.out, run_id, "cka.json"), "w") as f:
                json.dump(cka, f, indent=2)
        with open(os.path.join(a.out, run_id, "results.json"), "w") as f:
            json.dump(results, f, indent=2, default=float)
        print(f"\nresults in {os.path.join(a.out, run_id)}/")
    elif a.cmd == "cka":
        entries = []
        for rd in [r.strip() for r in a.runs.split(",") if r.strip()]:
            rid = os.path.basename(os.path.normpath(rd))
            entries += [(f"{x}@{run_tag(rid)}", os.path.join(rd, x)) for x in sorted(os.listdir(rd))
                        if os.path.exists(os.path.join(rd, x, "bank.npz"))]
        print(json.dumps(linear_cka_table(entries), indent=2))


if __name__ == "__main__":
    main()
