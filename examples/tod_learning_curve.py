"""Cleared vs not cleared, for free: gradient-boosted trees trained on more and more outcomes in world 1 and world 2.
For each: worst regret over the training interventions (against the doctor who knows the intervention, 200 held-out
records of each kind, seed 4242), and how far its nine intervention probes sit from the robust ideal's (mean absolute
difference of the follow rates at +-3 h, 200 normal-ward records, seed 777). CPU, a few minutes.

    python examples/tod_learning_curve.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_worlds import time_of_day_llm as L
from causal_worlds import time_of_day_world as w


def feats(x):
    a = 2 * np.pi * x["clocks"] / 24
    return np.concatenate([np.sin(a).reshape(len(a), -1), np.cos(a).reshape(len(a), -1),
                           np.nan_to_num(x["light"], nan=-1), x["cort"], x["temp"]], 1)


def probe_rates(decide, x):
    return {p: float(np.nanmean([L.follow_rates(decide, x, p)[k] for k in ("-3", "+3")])) for p in L.PROBES}


def main():
    out = {}
    for world, sizes in [(1, (12000, 50000, 200000)), (2, (12000, 25000, 50000, 100000, 200000))]:
        w.set_world(world)
        rng = np.random.default_rng(4242)
        gate = {}
        for kind, _ in w.TRAIN_FAMILY:
            regs = [w.regime_of_kind(rng, kind) for _ in range(200)]
            eps = [w.sample(1, r, rng) for r in regs]
            x = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
            t = w.in_window(x["T"])
            gate[kind] = (x, t, float(np.mean(np.array([w.bayes_aware(e, r)[0] for e, r in zip(eps, regs)]) == t)),
                          float(np.mean(w.bayes_mixture(x, True, jet_lag=True) == t)))
        px = w.sample(200, w.TEST_REGIMES[0], np.random.default_rng(777))
        ideal = probe_rates(lambda y: w.bayes_mixture(y, True, jet_lag=True), px)
        vote = probe_rates(w.majority_vote, px)
        out[f"world {world}"] = {"ideal_worst_regret": max(100 * (g[2] - g[3]) for g in gate.values()),
                                 "ideal_probes": ideal, "vote_probes": vote, "trees": {}}
        big = w.sample_training(max(sizes), True, np.random.default_rng(13))
        X, y = feats(big), w.in_window(big["T"])
        for n in sizes:
            m = HistGradientBoostingClassifier(max_iter=800, max_leaf_nodes=63, random_state=0).fit(X[:n], y[:n])
            reg = {k: 100 * (g[2] - float(np.mean(m.predict(feats(g[0])) == g[1]))) for k, g in gate.items()}
            pr = probe_rates(lambda z: m.predict(feats(z)).astype(bool), px)
            dist = float(np.mean([abs(pr[p] - ideal[p]) for p in ideal]))
            dvote = float(np.mean([abs(pr[p] - vote[p]) for p in vote]))
            out[f"world {world}"]["trees"][n] = {"worst_regret": max(reg.values()), "regret": reg, "probes": pr,
                                                 "distance_to_ideal": dist, "distance_to_vote": dvote}
            print(f"world {world}, trees on {n:6d} outcomes: worst regret {max(reg.values()):5.1f} pts, "
                  f"probe distance to ideal {dist:.2f}, to vote {dvote:.2f}", flush=True)
        print(f"world {world}: ideal's worst regret {out[f'world {world}']['ideal_worst_regret']:.1f} pts", flush=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/tables/time_of_day_learning_curve.json", "w"), indent=1)


if __name__ == "__main__":
    main()
