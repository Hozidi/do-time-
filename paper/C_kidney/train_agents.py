"""
Kidney world over time: train the three sequence agents for one seed and score them (CPU, about 5 minutes a seed).

  told the break         trained on every kind, and told at each visit which clock is broken (the reference)
  across interventions   trained on every kind, never told (the agent the gate certifies)
  without clock breaks   trained on normal and injury patients only (it has never seen a broken clock)

Each is scored on 3,000 fresh patients of each kind (the same patients for every agent and every seed) by
kidney_time.evaluate: progression calls, false alarms, missed progressions, stage accuracy and P30. The gate:
"across interventions" must be within 3 points of "told the break" on progression calls, for every kind.

    python paper/C_kidney/train_agents.py --seed 0      # writes train_agents_seed0.json (with the CKD-EPI rows)
    python paper/C_kidney/train_agents.py --seed 1      # adds seed 1 to train_agents_seeds12.json
    python paper/C_kidney/train_agents.py --seed 2

The agents are saved as checkpoints/kidney/kidney_agent_{0,1,2}.pt (seed 0) or
checkpoints/kidney/kidney_agent_{i}_s{seed}.pt. The saved results used 2 CPU threads for seed 0 and 1 for seeds 1 and 2 (the
defaults below); other thread counts or machines can change the last digits, since training sums in another order.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import kidney_time as KT
from causal_worlds import kidney_world as KW

ARMS = {"aware reader (knows the intervention)": (KT.KINDS, True),
        "trained across interventions": (KT.KINDS, False),
        "trained without clock breaks": (("normal", "injury"), False)}
REF = "aware reader (knows the intervention)"


def main(seed: int, threads: int):
    torch.set_num_threads(threads)
    p = KW.calibrate(np.random.default_rng(0), n=8000)
    (ROOT / "checkpoints/kidney").mkdir(parents=True, exist_ok=True)
    models = {}
    for i, (name, (kinds, aware)) in enumerate(ARMS.items()):
        t0 = time.time()
        # seed 0 used training seeds 7, 8, 9; seed s uses 7 + i + 100 s
        models[name] = KT.train_agent(kinds, aware, n_patients=80000, steps=5000, rng_seed=7 + i + 100 * seed, p=p,
                                      log=lambda s: None)
        tag = "" if seed == 0 else f"_s{seed}"
        torch.save({"state": models[name][0].state_dict(), "norm": models[name][1]},
                   ROOT / "checkpoints/kidney" / f"kidney_agent_{i}{tag}.pt")
        print(f"seed {seed}, {name}: trained in {time.time() - t0:.0f} s", flush=True)

    rows = {}
    for kind in KT.KINDS:
        x = KT.sample(3000, kind, np.random.default_rng(500 + KT.KINDS.index(kind)), p)
        r = {nm: KT.evaluate(x, e) for nm, e in KT.lab_egfr(x).items()} if seed == 0 else {}
        for name, (m, norm) in models.items():
            r[name] = KT.evaluate(x, KT.agent_estimate(m, norm, x, aware=name.startswith("aware")))
        rows[kind] = r

    for metric in ("progression_acc", "false_alarm", "missed", "stage", "p30"):
        print(f"\n{metric}")
        print(f"{'':42s}" + "".join(f"{k:>13s}" for k in KT.KINDS))
        for nm in rows["normal"]:
            print(f"{nm:42s}" + "".join(f"{rows[k][nm][metric]:13.1f}" for k in KT.KINDS))
    for nm in ("trained across interventions", "trained without clock breaks"):
        gap = {k: rows[k][REF]["progression_acc"] - rows[k][nm]["progression_acc"] for k in KT.KINDS}
        print(f"\ngate, {nm}: worst gap {max(gap.values()):.1f} points ({max(gap, key=gap.get)}); "
              f"{'clears' if max(gap.values()) <= 3 else 'fails'} the 3-point gate")

    if seed == 0:
        json.dump({"params": p.__dict__, "rows": rows}, open(HERE / "train_agents_seed0.json", "w"),
                  indent=1, default=float)
    else:
        path = HERE / "train_agents_seeds12.json"
        allseeds = json.load(open(path)) if path.exists() else {}
        allseeds[str(seed)] = rows
        json.dump(allseeds, open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: 2 for seed 0, else 1)")
    a = ap.parse_args()
    main(a.seed, a.threads or (2 if a.seed == 0 else 1))
