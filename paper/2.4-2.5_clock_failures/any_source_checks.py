"""
Section 2.5, "Removing the trusted reference" and "A harder pair" (CPU, about 8 minutes): no source is privileged. Each ward has at most one broken source, with
equal chances: the server (all four clocks), the light (the whole daylight curve, shifted, so it still looks natural),
or the body (cortisol and temperature together).

    python paper/2.4-2.5_clock_failures/any_source_checks.py     # needs checkpoints/ward/state.pt

  1  reachability: the regret no policy can avoid in world 3, bracketed as in ward_checks.py
  2  the frozen world-2 WardPFN and the ideal readers in world 3's wards
  3  the matched scenarios A to D: the same records, one source moved at a time, so every source decides once
       A  server says T + d, light and body say T        -> the time is T        (dose)
       B  server and body say T + d, light says T        -> the time is T + d    (wait)
       C  server and light say T + d, body says T        -> the time is T + d    (wait)
       D  server and light say T, body says T + d        -> the time is T        (dose)
     with T inside a dose window and T + d outside it; d = +-3, +-4, +-5 h. A to B moves only the body, A to C only
     the light, B to D only the server.
  4  history: the world-3 ideal reading 12 hours of rounds against the same ideal reading the present round only

Writes any_source_checks.json. The scores of the models trained in this world are in any_source_training.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import time_of_day_pfn as P
from causal_worlds import time_of_day_world as w
from causal_worlds.world3 import WARDS3, WARDS3_SMALL, bayes_independent3, scenarios, ward_errors

OUT = {}


def world2_ideal(x):
    """World 2's robust ideal reader, with world 2's break sizes (1 to 6 hours): it never thinks the light moved."""
    keep, w.SHIFTS = w.SHIFTS, np.r_[-np.arange(6.0, 0.5, -1.0), np.arange(1.0, 6.5, 1.0)]
    try:
        return w.bayes_mixture(x, True, jet_lag=True)
    finally:
        w.SHIFTS = keep


def readers(model):
    return {"world-2 WardPFN (frozen)": P.decide_records(model, 25, "cpu"),
            "world-3 ideal (source-aware)": w.bayes_world3,
            "independent-fault ideal": bayes_independent3,
            "world-2 ideal (the light never shifts)": world2_ideal,
            "vote over cues": w.majority_vote,
            "vote over sources": lambda x: w.in_window(w.source_vote_time(x))}


# ------------------------------------------------------------------------------------------------- 1 reachability
def _grid_regime(rng, kind):
    s = float(rng.choice(w.SHIFTS))
    return {"server shifted": w.Regime(kind, server_shift=s), "sun shifted": w.Regime(kind, sun_shift=s),
            "body shifted": w.Regime(kind, jet_lag=s)}.get(kind, w.Regime(kind))


def _grid_sample(reg, rng):
    """One record, with the patient's chronotype drawn from the readers' grid so their model is exact."""
    x = w.sample(1, reg, rng)
    wt = np.exp(-0.5 * (w.CHRONO / w.SD_CHRONO) ** 2)
    base = float(rng.choice(w.CHRONO, p=wt / wt.sum()))
    t = x["T"][:, None] - w.LAG[None]
    nc, nt = x["cort"] - w.cortisol(t + x["chrono"][:, None]), x["temp"] - w.temperature(t + x["chrono_t"][:, None])
    x["chrono"], x["chrono_t"] = np.array([base + reg.jet_lag]), np.array([base + w.DESYNC * reg.jet_lag])
    x["cort"], x["temp"] = w.cortisol(t + x["chrono"][:, None]) + nc, w.temperature(t + x["chrono_t"][:, None]) + nt
    return x


def reachability(n_per_kind=1500, draws=20000, seed=4242):
    rng = np.random.default_rng(seed)
    kinds = [k for k, _ in w.TRAIN_FAMILY_3]
    lp0, inw = np.log(w.prior_density()), w.in_window(w.GRID)
    logA, logB, aware_ok, truth, kind_id = [], [], [], [], []
    for i, kind in enumerate(kinds):
        regs = [_grid_regime(rng, kind) for _ in range(n_per_kind)]
        eps = [_grid_sample(r, rng) for r in regs]
        x = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
        tr = w.in_window(x["T"])
        aware_ok.append(np.array([w.bayes_aware(e, r)[0] for e, r in zip(eps, regs)]) == tr)
        truth.append(tr)
        kind_id.append(np.full(n_per_kind, i))
        for c0 in range(0, n_per_kind, 250):
            J = w.world3_kind_logliks({k: v[c0:c0 + 250] for k, v in x.items()}) + lp0[None, None]
            logB.append(logsumexp(J, 2))
            logA.append(logsumexp(np.where(inw[None, None], J, -np.inf), 2))
    logA, logB = np.concatenate(logA), np.concatenate(logB)
    aware_ok, truth, kind_id = np.concatenate(aware_ok), np.concatenate(truth), np.concatenate(kind_id)
    m = logB.max(1, keepdims=True)
    A, B = np.exp(logA - m), np.exp(logB - m)
    half = np.arange(len(truth)) % 2 == 0

    def regrets(lams, idx):
        ok = ((lams @ A[idx].T) / (lams @ B[idx].T) > 0.5) == truth[idx][None]
        k = kind_id[idx]
        return np.stack([100 * (aware_ok[idx][k == i].mean() - ok[:, k == i].mean(1)) for i in range(len(kinds))], 1)

    train = np.array([q for _, q in w.TRAIN_FAMILY_3])
    cands = np.vstack([train, np.random.default_rng(seed + 1).dirichlet(np.ones(len(kinds)), draws)])
    R_ = np.vstack([regrets(cands[i:i + 1000], half) for i in range(0, len(cands), 1000)])
    lo, up = cands[np.argmax((cands * R_).sum(1))], cands[np.argmin(R_.max(1))]
    r_lo, r_up, r_tr = (regrets(c[None], ~half)[0] for c in (lo, up, train))
    return {"lower_bound_points": round(float(lo @ r_lo), 1), "upper_bound_points": round(float(r_up.max()), 1),
            "training_prior_regret_by_kind": dict(zip(kinds, np.round(r_tr, 1).tolist())),
            "best_prior_regret_by_kind": dict(zip(kinds, np.round(r_up, 1).tolist())),
            "records_per_kind": n_per_kind}


# ------------------------------------------------------------------------------------------------------- 4 history
def history():
    rng = np.random.default_rng(5)
    xs = {reg.name: w.sample(500, reg, rng) for reg in WARDS3}
    full = {n: w.bayes_world3(x) == w.in_window(x["T"]) for n, x in xs.items()}
    night = {n: ~((x["T"] % 24 >= 6.5) & (x["T"] % 24 <= 17.5)) for n, x in xs.items()}
    w.set_world(3, history=(0,))                                 # the same ideal, reading the present round only
    now = {n: w.bayes_world3({**x, **{k: x[k][:, -1:] for k in ("clocks", "light", "cort", "temp")}})
           == w.in_window(x["T"]) for n, x in xs.items()}
    w.set_world(3)
    pct = lambda a: round(100 * (1 - float(a.mean())), 1)
    return {n: {"error, 12 hours of rounds": pct(full[n]), "error, present round only": pct(now[n]),
                "night records": int(night[n].sum()), "night error, 12 hours": pct(full[n][night[n]]),
                "night error, present only": pct(now[n][night[n]])} for n in xs}


def main(path):
    w.set_world(3)
    model = P.build_model()
    model.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
    model.eval()
    rd = readers(model)
    OUT["reachability"] = reachability()
    print("reachability", OUT["reachability"], flush=True)
    w.set_world(3, server_min=1.0)                               # why world 3's breaks start at 2 hours
    OUT["reachability with 1-hour breaks"] = reachability()
    print("reachability with 1-hour breaks", OUT["reachability with 1-hour breaks"], flush=True)
    w.set_world(3)
    OUT["wards"] = ward_errors(rd)
    OUT["small breaks (stress, 1 hour)"] = ward_errors(rd, wards=WARDS3_SMALL)
    OUT["scenarios"] = scenarios(rd)
    OUT["history"] = history()
    json.dump(OUT, open(HERE / "any_source_checks.json", "w"), indent=1)
    print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "checkpoints/ward/state.pt")
