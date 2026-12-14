"""
Offline probes on finished LLM arms: does the residual stream carry how wrong the clock is?

For each arm's probe_data.npz (written by run_arm, which now also stores what the agent observed as obs_<node>),
fits a ridge probe per recorded layer, with folds grouped by episode, for three targets:
    latent_true          the hidden time itself (world.latent, onset in the patient world)
    clock                the recorded time (obs_<clock>)
    clock_error          obs_<clock> - latent_true: what an agent must know to discount a lying clock

    modal volume get lcw-results RUN_ID runs/RUN_ID
    python examples/analyse_clock_probe.py runs/RUN_ID --latent onset --clock rec_onset
"""
import argparse
import glob
import os

import numpy as np


def _ridge(X, y, lam):
    """Ridge fit returning a predictor. Uses the n x n (dual) system when rows are fewer than columns,
    which is the case for LLM residual streams (about 1,000 episodes, 4,096 dimensions)."""
    n, d = X.shape
    if n < d:
        alpha = np.linalg.solve(X @ X.T + lam * np.eye(n), y)
        return lambda Z: Z @ (X.T @ alpha)
    w = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)
    return lambda Z: Z @ w


def ridge_cv_r2(H, y, groups, lambdas=(1e-1, 1, 10, 100, 1e3, 1e4), k=5, seed=0):
    """Grouped k-fold ridge; lambda picked on an inner split of each training fold. Returns out-of-fold R^2."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % k))
    f = np.array([fold_of[g] for g in groups])
    pred = np.zeros_like(y, dtype=float)
    for i in range(k):
        tr, te = f != i, f == i
        mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-6
        X, Xt = (H[tr] - mu) / sd, (H[te] - mu) / sd
        ym = y[tr].mean()
        inner = rng.random(tr.sum()) < 0.8
        best, best_err = lambdas[0], np.inf
        for lam in lambdas:   # choose lambda on an 80/20 split inside the training fold
            fit = _ridge(X[inner], y[tr][inner] - ym, lam)
            err = ((fit(X[~inner]) + ym - y[tr][~inner]) ** 2).mean()
            if err < best_err:
                best, best_err = lam, err
        pred[te] = _ridge(X, y[tr] - ym, best)(Xt) + ym
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--latent", default="onset")
    ap.add_argument("--clock", default="rec_onset")
    a = ap.parse_args()
    for path in sorted(glob.glob(os.path.join(a.run_dir, "*", "probe_data.npz"))):
        d = np.load(path)
        if f"obs_{a.clock}" not in d:
            print(f"{path}: no obs_{a.clock} (run made before the probe patch, or {a.clock} not in this tier)")
            continue
        last = d["t"] == d["t"].max()   # final decision of each episode, as in the CPU experiment
        H, groups = d["h"][last], d["episode"][last]
        lat, clk = d[a.latent][last].astype(float), d[f"obs_{a.clock}"][last].astype(float)
        targets = {"latent_true": lat, "clock": clk, "clock_error": clk - lat}
        arm = os.path.basename(os.path.dirname(path))
        for li in range(H.shape[1]):
            r2 = {k: ridge_cv_r2(H[:, li].astype(np.float64), v, groups) for k, v in targets.items()}
            print(f"{arm:10s} layer-slot {li}:  " + "  ".join(f"{k} R2={v:.3f}" for k, v in r2.items()))


if __name__ == "__main__":
    main()
