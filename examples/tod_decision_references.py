"""Reference doctors for Experiment D: for every decision task and every test ward of world 2, the error (%) of the
doctor who knows the intervention, the robust ideal (not told it) and the clean ideal, each reading the task's window
off its posterior over the hour; the same records as w.error_table(500, 0). CPU, a few minutes.

    python examples/tod_decision_references.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_worlds import time_of_day_pfn as P
from causal_worlds import time_of_day_world as w


def main(n: int = 500, seed: int = 0):
    w.set_world(2)
    rng = np.random.default_rng(seed)
    out = {}
    for reg in w.TEST_REGIMES:
        x = w.sample(n, reg, rng)
        posts = {"knows the break": w.bayes_aware(x, reg, post=True),
                 "robust ideal": w.bayes_mixture(x, True, jet_lag=True, post=True),
                 "clean ideal": w.bayes_mixture(x, False, post=True)}
        out[reg.name] = {task: {k: 100.0 * float(np.mean((p @ f(w.GRID).astype(float) > 0.5) != f(x["T"])))
                                for k, p in posts.items()} for task, f in P.TASKS.items()}
        print(reg.name, {t: round(v["robust ideal"], 1) for t, v in out[reg.name].items()}, flush=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/tables/time_of_day_decision_references.json", "w"), indent=1)


if __name__ == "__main__":
    main()
