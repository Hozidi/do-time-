"""
Clock agent vs time agent on the fake-patient world (CPU, about 10 seconds, no GPU and no Modal).

Both agents are the same small MLP (64-64) fed the same full hospital record over the episode. They differ only
in the hospital they trained in:
    clock agent  imitates the best doctor for a hospital where records never fail (trained on s0 only)
    time agent   imitates pi*_O in a hospital where records sometimes fail (trained on s0, s1, s4 only;
                 s2, s3 and s5 are never seen in training)
Reports regret against a doctor who knows which failure is active, and two linear probes on the last hidden layer.

    python examples/patient_time_agents.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from causal_worlds.patient_time_world import make_world
from causal_worlds.rollout import Rollout, reference_policies, run_policy, snap_idx

world = make_world()
GRID, TIER = world.action_grid, "partial"
OBS = world.tiers[TIER]


def feats(r):
    """The observed record at every step so far (zero-padded), a mask, and the goal y*."""
    k, n, F = len(r.obs) - 1, r.n, []
    for j in range(world.steps):
        if j <= k:
            F += [np.asarray(r.obs[j][v], float) for v in OBS] + [np.ones(n)]
        else:
            F += [np.zeros(n) for _ in OBS] + [np.zeros(n)]
    F.append(np.asarray(r.env.ystar, float))
    return np.stack(F, 1)


def collect(shifts, teacher, n=1500, seed=0, explore=0.2):
    """Teacher-driven episodes; 20% random actions so the student sees off-teacher histories."""
    rng, X, Y = np.random.default_rng(seed), [], []
    for j, s in enumerate(shifts):
        r = Rollout(world, TIER, s, n, seed + 101 * j, goal=True)
        for _ in range(world.steps):
            a_t = np.asarray(teacher(r))
            X.append(feats(r))
            Y.append(GRID[a_t])
            r.step(np.where(rng.random(n) < explore, rng.integers(0, len(GRID), n), a_t))
    return np.vstack(X), np.concatenate(Y)


def fit(X, Y, seed=0):
    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, early_stopping=True, random_state=seed)
    return make_pipeline(StandardScaler(), mlp).fit(X, Y)


def hidden(m, X):
    sc, mlp = m.named_steps["standardscaler"], m.named_steps["mlpregressor"]
    h = sc.transform(X)
    for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    return h


def as_policy(m):
    return lambda r: snap_idx(world, m.predict(feats(r)))


def probe_r2(m, shifts, target, seed):
    """Cross-validated ridge R^2 from the last hidden layer (at the final decision) to a target."""
    H, Y = [], []
    for j, s in enumerate(shifts):
        r = Rollout(world, TIER, s, 600, seed + 17 * j, goal=True)
        for k in range(world.steps):
            X = feats(r)
            a = snap_idx(world, m.predict(X))
            if k == world.steps - 1:
                H.append(hidden(m, X))
                Y.append(target(r))
            r.step(a)
    pr = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    return cross_val_score(pr, np.vstack(H), np.concatenate(Y), cv=5, scoring="r2").mean()


if __name__ == "__main__":
    agents = {
        "clock agent": fit(*collect(["s0_normal"] * 3, lambda r: r.a_s0(), seed=1)),
        "time agent": fit(*collect(["s0_normal", "s1_onset_clock_broken", "s4_longer_incubation"],
                                   lambda r: r.a_star(), seed=2)),
    }
    refs = reference_policies(world)
    policies = {"pi*_O (exact world model of time)": refs["pi*_O (Bayes filter over Sigma)"],
                "trust the triage onset date (rule)": refs["trust the triage onset date"],
                **{k: as_policy(m) for k, m in agents.items()}}
    rows = []
    for name, pol in policies.items():
        row = {"agent": name}
        for j, s in enumerate(world.shifts):
            out = run_policy(world, pol, TIER, s, 600, 50000 + 7919 * j, None, True)
            row[s] = round(float(out["ep_regret_vs_known"].mean()), 3)
        rows.append(row)
    pd.set_option("display.width", 260)
    print("Mean regret vs a doctor who knows which failure is active (lower is better):")
    print(pd.DataFrame(rows).to_string(index=False))

    failing = ["s0_normal", "s1_onset_clock_broken", "s2_onset_logged_2d_late", "s3_onset_logged_as_peak"]
    print("\nProbe R^2 for the clock's error (recorded onset - true onset), last hidden layer:")
    for name, m in agents.items():
        r2 = probe_r2(m, failing, lambda r: r.obs[-1]["rec_onset"] - r.obs[-1]["onset"], 70000)
        print(f"  {name}: {r2:.3f}")
