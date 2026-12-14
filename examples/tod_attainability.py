"""Step 0 for any Richens & Everitt experiment in the time-of-day world: can ANY single policy reach low regret?

For each kind of training intervention, compare on the same records:
    the doctor who knows the intervention (the best policy for that shift), and
    the robust ideal doctor, who is not told it (the best single policy across the family).
The gap is the regret no agent can avoid. If it is large for some intervention, that intervention leaves no mark of
its own on what the agent sees, the theorem's premise cannot be met, and no trained agent should be expected to
clear the bound. CPU only, a minute or two.

    python examples/tod_attainability.py --world 1
    python examples/tod_attainability.py --world 2 --desync 0.5 --server-min 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_worlds import time_of_day_world as w


def attainability(n: int = 200, seed: int = 4242) -> dict:
    rng = np.random.default_rng(seed)
    rows = {}
    for kind, _ in w.TRAIN_FAMILY:
        regs = [w.regime_of_kind(rng, kind) for _ in range(n)]
        eps = [w.sample(1, r, rng) for r in regs]
        x = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
        t = w.in_window(x["T"])
        aware = float(np.mean(np.array([w.bayes_aware(e, r)[0] for e, r in zip(eps, regs)]) == t))
        robust = float(np.mean(w.bayes_mixture(x, True, jet_lag=True) == t))
        vote = float(np.mean(w.majority_vote(x) == t))
        rows[kind] = {"knows the break": aware, "best single policy": robust, "majority vote": vote}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--desync", type=float, default=0.5)
    ap.add_argument("--server-min", type=float, default=1.0)
    ap.add_argument("--sd-chrono", type=float, default=0.75)
    ap.add_argument("--sd-body", type=float, default=0.15)
    ap.add_argument("--continuous", action="store_true", help="server offsets not in whole hours")
    ap.add_argument("--history", default="3,2,1,0", help="hours before now of each round, e.g. 12,9,6,3,2,1,0")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    w.set_world(a.world, a.desync, a.server_min, a.sd_chrono, a.sd_body, not a.continuous,
                tuple(float(h) for h in a.history.split(",")))
    rows = attainability(a.n)
    print(f"world {a.world} (desync {w.DESYNC}, server offsets {w.SERVER_MIN} to 6 h{' in whole hours' if w.WHOLE_HOURS else ''}, "
          f"chronotype sd {w.SD_CHRONO} h, body noise {w.SD_BODY}, rounds {w.LAG.astype(int).tolist()} h ago), {a.n} records per break")
    for k, r in rows.items():
        print(f"  {k:28s} knows {r['knows the break']:.3f}  best single {r['best single policy']:.3f}  "
              f"unavoidable regret {100 * (r['knows the break'] - r['best single policy']):5.1f} pts  "
              f"vote regret {100 * (r['knows the break'] - r['majority vote']):5.1f} pts")
    worst = max(rows, key=lambda k: rows[k]["knows the break"] - rows[k]["best single policy"])
    print(f"  worst unavoidable regret: {100 * (rows[worst]['knows the break'] - rows[worst]['best single policy']):.1f}"
          f" pts ({worst})")


if __name__ == "__main__":
    main()
