"""
Tables 1 and 2 and the first half of Section 2.5, recomputed on a laptop (a few minutes, no GPU).

    python paper/2.4-2.5_clock_failures/ward_checks.py        # needs checkpoints/ward/state.pt

What it computes, in the order of ward_checks.json:
  follow_rates            which cues WardPFN follows when a group of cues is moved by three hours
  outside_family          faults it never trained on (a lamp at night, offsets of a fraction of an hour)
  test_wards              Table 1: dosing errors in each test ward, 500 records each
  ward_size_server_ward   how error falls with 1, 5 and 25 records (32.2%, 12.0%, 2.2%)
  mixed_wards             wards that mix patients with different faults (44.6%)
  lower_bounds            Table 2: bounds on the regret no single policy can avoid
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
from causal_worlds import kidney_world as KW
from causal_worlds import time_of_day_pfn as P
from causal_worlds import time_of_day_world as w
from causal_worlds.interventions import intervene

K = 25                    # records per ward when the WardPFN reads (as in the original table)
OUT = {}


def wilson(k, n, z=1.96):
    """95 % Wilson interval for k successes in n, in %."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def err(decide, x):
    wrong = decide(x) != w.in_window(x["T"])
    return {"error": round(100 * float(wrong.mean()), 1), "wrong": int(wrong.sum()), "n": int(len(wrong)),
            "ci95": wilson(int(wrong.sum()), len(wrong))}


def move(x, parts, d):
    """Move each listed cue as if the time were d hours later for it (keeping each reading's own noise)."""
    y = x
    for what, idx in parts:
        y = intervene(y, what, idx, d)
    return y


def follow(decide, x, parts, deltas=(-3.0, 3.0)):
    """Among records the reader gets right, where the true and the moved time call for different answers, the share
    whose answer follows the move (0: ignores it, 1: follows it), averaged over the deltas; and how many records."""
    true = w.in_window(x["T"])
    right = decide(x) == true
    rates, n = [], 0
    for d in deltas:
        moved = w.in_window(x["T"] + d)
        m = (moved != true) & right
        if m.any():
            rates.append(float(np.mean(decide(move(x, parts, d))[m] == moved[m])))
            n += int(m.sum())
    return {"follow": round(float(np.mean(rates)), 2), "records": n}


def with_light(x, fn):
    """A copy of x whose window light is fn(true round times) plus the original reading's noise."""
    t = x["T"][:, None] - w.LAG[None]
    y = dict(x)
    y["light"] = fn(t) + (x["light"] - w.sun(t))
    return y


def bayes_independent(x):
    """The ideal reader of a world where each clock fails on its own (w.P_INDEPENDENT rates), the window is blocked
    with chance 0.10 and the body clock jet-lagged with chance 0.10, all independently."""
    q = w.P_INDEPENDENT
    q0 = 1.0 - sum(q.values())
    total = 0.0
    for d in range(4):
        y = x["clocks"][..., d]
        comps = [np.log(q0) + w.ll_clock(y, 0.0)]
        comps += [np.log(q["shifted"] / len(w.SHIFTS)) + w.ll_clock(y, s) for s in w.SHIFTS]
        comps += [np.log(q["drifting"] / len(w.DRIFTS)) + w.ll_clock(y, v) for v in w.DRIFTS]
        comps += [np.full((len(y), len(w.GRID)), np.log(q["random"]) - w.R * np.log(24.0))]
        total = total + logsumexp(np.stack(comps), 0)
    total = total + np.logaddexp(np.log(0.9) + w.ll_light(x["light"]), np.log(0.1) + w.ll_light_blocked(x["light"]))
    body = [np.log(0.9) + w.ll_body(x["cort"], x["temp"])]
    body += [np.log(0.1 / len(w.JETS)) + w.ll_body(x["cort"], x["temp"], j) for j in w.JETS]
    return w._decide(total + logsumexp(np.stack(body), 0))


GROUPS = {"one clock": [("clocks", [0])], "two clocks": [("clocks", [0, 1])], "three clocks": [("clocks", [0, 1, 2])],
          "four clocks (the server)": [("clocks", [0, 1, 2, 3])], "window light (the sun)": [("light", None)],
          "cortisol": [("cort", None)], "temperature": [("temp", None)], "body (both signals)": [("body", None)],
          "server and sun": [("clocks", [0, 1, 2, 3]), ("light", None)],
          "server and body": [("clocks", [0, 1, 2, 3]), ("body", None)],
          "sun and body": [("light", None), ("body", None)],
          "everything (the time itself changed)": [("clocks", [0, 1, 2, 3]), ("light", None), ("body", None)]}


def world2_checks(model):
    readers = {"WardPFN": P.decide_records(model, K, "cpu"),
               "robust ideal": lambda x: w.bayes_mixture(x, True, jet_lag=True),
               "independent-fault ideal": bayes_independent,
               "clean ideal": lambda x: w.bayes_mixture(x, False), "majority vote": w.majority_vote}

    # points 3 and 7: follow rates for groups of cues, on normal-ward records
    x = w.sample(500, w.TEST_REGIMES[0], np.random.default_rng(777))
    OUT["follow_rates"] = {g: {r: follow(dec, x, parts) for r, dec in readers.items()} for g, parts in GROUPS.items()}
    dist = lambda a: round(float(np.mean([abs(OUT["follow_rates"][g][a]["follow"] - OUT["follow_rates"][g]["robust ideal"]
                                              ["follow"]) for g in GROUPS])), 3)
    OUT["follow_distance_to_robust_ideal"] = {r: dist(r) for r in readers if r != "robust ideal"}

    # point 1 and 2: breaks outside the family
    rng = np.random.default_rng(31)
    out = {}
    xl = with_light(w.sample(500, w.TEST_REGIMES[0], rng), lambda t: np.maximum(w.sun(t), 0.6))
    told = lambda y: w.bayes_aware(y, w.TEST_REGIMES[0], use=("clocks", "body"))
    out["lamp on at night (light at least 0.6)"] = {**{r: err(d, xl) for r, d in readers.items()},
                                                   "reader told the light is wrong": err(told, xl)}
    for s in (2.5, 3.5):
        reg = w.Regime(f"server +{s} h", server_shift=s)
        xs = w.sample(500, reg, rng)
        out[f"server +{s} h (not whole hours)"] = {**{r: err(d, xs) for r, d in readers.items()},
                                                    "reader told the break": err(lambda y, g=reg: w.bayes_aware(y, g), xs)}
    OUT["outside_family"] = out

    # point 5 and the reference table: the 12 test wards on the records of the original table
    rng = np.random.default_rng(0)
    wards, table = {}, {}
    for reg in w.TEST_REGIMES:
        xr = w.sample(500, reg, rng)
        wards[reg.name] = xr
        table[reg.name] = {r: err(d, xr) for r, d in readers.items()}
        table[reg.name]["reader told the break"] = err(lambda y, g=reg: w.bayes_aware(y, g), xr)
    OUT["test_wards"] = table

    # point 6: ward size, and wards that mix records with different breaks
    srv = wards["server +3 h (four clocks wrong)"]
    OUT["ward_size_server_ward"] = {str(k): err(P.decide_records(model, k, "cpu"), srv) for k in (1, 5, 25)}
    fam = list(wards)[:6]                                            # the six in-family test wards
    pool = {key: np.concatenate([wards[n][key] for n in fam]) for key in srv}
    label = np.repeat(np.arange(len(fam)), 500)
    perm = np.random.default_rng(5).permutation(len(label))
    mixed = {key: v[perm] for key, v in pool.items()}
    wrong = np.empty(len(label), bool)
    wrong[perm] = P.decide_records(model, K, "cpu")(mixed) != w.in_window(mixed["T"])
    OUT["mixed_wards"] = {n: {"pure ward": table[n]["WardPFN"]["error"],
                              "mixed ward": round(100 * float(wrong[label == i].mean()), 1),
                              "ci95_mixed": wilson(int(wrong[label == i].sum()), 500)} for i, n in enumerate(fam)}


def bound_time_of_day(world: int, n: int = 4000, seed: int = 11):
    """Two-point lower bound (attainability proposition, part b) for the pair server shifted / patient jet-lagged:
    every policy has regret at least this, in points, under one of the two (against a reader told the kind of break;
    a reader told the exact size does at least as well, so the gate's gap is at least as large)."""
    if world == 1:
        w.set_world(1)
    else:
        w.set_world(2)
    lp0 = np.log(w.prior_density())[None]
    inw = w.in_window(w.GRID)

    def joint(x, kind):                         # (n, G) log p(x, t | kind)
        lt, bd = w.ll_light(x["light"]), w.ll_body(x["cort"], x["temp"])
        if kind == "server shifted":
            c = logsumexp(np.stack([sum(w.ll_clock(x["clocks"][..., d], s) for d in range(4)) for s in w.SHIFTS]), 0)
            return c - np.log(len(w.SHIFTS)) + lt + bd + lp0
        a0 = sum(w.ll_clock(x["clocks"][..., d], 0.0) for d in range(4))
        b = logsumexp(np.stack([w.ll_body(x["cort"], x["temp"], j) for j in w.JETS]), 0) - np.log(len(w.JETS))
        return a0 + lt + b + lp0

    rng = np.random.default_rng(seed)
    eps = [w.sample(1, w.regime_of_kind(rng, "server shifted"), rng) for _ in range(n)]
    x = {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
    terms = []
    for i0 in range(0, n, 500):
        xi = {k: v[i0:i0 + 500] for k, v in x.items()}
        jI, jJ = joint(xi, "server shifted"), joint(xi, "patient jet-lagged")
        mI, mJ = logsumexp(jI, 1), logsumexp(jJ, 1)
        pI = np.exp(jI - mI[:, None]) @ inw
        pJ = np.exp(jJ - mJ[:, None]) @ inw
        dI, dJ = np.abs(2 * pI - 1), np.abs(2 * pJ - 1)
        differ = (pI > 0.5) != (pJ > 0.5)
        terms.append(np.where(differ, np.minimum(dI, np.exp(np.minimum(mJ - mI, 50.0)) * dJ), 0.0))
    t = 100 * 0.5 * np.concatenate(terms)
    w.set_world(2)
    return {"lower_bound_points": round(float(t.mean()), 1), "se": round(float(t.std() / np.sqrt(n)), 2), "records": n}


def bound_kidney(n: int = 20000, seed: int = 12):
    """The same bound for the exact stage at one kidney visit, pair diet / steroids (six actions: on records where
    the two kinds' best stages differ, a policy misses at least one, losing that kind's margin over its runner-up)."""
    p = KW.calibrate(np.random.default_rng(0), n=8000)
    x = KW.sample(n, "diet", np.random.default_rng(seed), p)
    prior = ((KW.GRID >= 8) & (KW.GRID <= 130)).astype(float) + 1e-6
    st = KW.stage(KW.GRID)
    terms = []
    for i0 in range(0, n, 200):
        xi = {k: v[i0:i0 + 200] for k, v in x.items()}
        out = {}
        for kind in ("diet", "steroids"):
            joint = KW.likelihood(xi, kind, p) * prior[None]
            sp = np.stack([joint[:, st == s].sum(1) for s in range(6)], 1)
            px = sp.sum(1)
            sp = sp / px[:, None]
            srt = np.sort(sp, 1)
            out[kind] = (px, sp.argmax(1), srt[:, -1] - srt[:, -2])
        (pI, aI, mI), (pJ, aJ, mJ) = out["diet"], out["steroids"]
        terms.append(np.where(aI != aJ, np.minimum(mI, pJ / pI * mJ), 0.0))
    t = 100 * 0.5 * np.concatenate(terms)
    return {"lower_bound_points": round(float(t.mean()), 1), "se": round(float(t.std() / np.sqrt(n)), 2), "records": n}


def _kind_logliks(x):
    """(n, 6, G) log p(x | t, kind) for the six kinds of TRAIN_FAMILY, sizes averaged as in w.bayes_mixture."""
    lt, lb, bd = w.ll_light(x["light"]), w.ll_light_blocked(x["light"]), w.ll_body(x["cort"], x["temp"])
    L0 = [w.ll_clock(x["clocks"][..., d], 0.0) for d in range(4)]
    A0 = sum(L0)
    rand = logsumexp(np.stack([np.log(0.25) - w.R * np.log(24.0) + A0 - L0[d] for d in range(4)]), 0)
    drift = logsumexp(np.stack([-np.log(4 * len(w.DRIFTS)) + A0 - L0[d] + w.ll_clock(x["clocks"][..., d], v)
                                for d in range(4) for v in w.DRIFTS]), 0)
    srv = logsumexp(np.stack([sum(w.ll_clock(x["clocks"][..., d], s) for d in range(4)) for s in w.SHIFTS]), 0) \
        - np.log(len(w.SHIFTS))
    jet = logsumexp(np.stack([w.ll_body(x["cort"], x["temp"], j) for j in w.JETS]), 0) - np.log(len(w.JETS))
    return np.stack([A0 + lt + bd, A0 + lb + bd, rand + lt + bd, drift + lt + bd, srv + lt + bd, A0 + lt + jet], 1)


def _grid_regime(rng, kind):
    """A break of the given kind with its size on the grids the ideal readers use (SHIFTS, DRIFTS, JETS), so that
    the readers' model of the world is exact and every Bayes reader below is truly optimal for its prior."""
    if kind == "window sensor blocked":
        return w.Regime(kind, window="blocked")
    if kind == "one device clock random":
        return w.Regime(kind, device=int(rng.integers(4)), device_kind="random")
    if kind == "one device clock drifting":
        return w.Regime(kind, device=int(rng.integers(4)), device_kind="drift", device_value=float(rng.choice(w.DRIFTS)))
    if kind == "server shifted":
        return w.Regime(kind, server_shift=float(rng.choice(w.SHIFTS)))
    if kind == "patient jet-lagged":
        return w.Regime(kind, jet_lag=float(rng.choice(w.JETS)))
    return w.Regime(kind)


def _grid_sample(reg, rng):
    """One record as w.sample draws it, except that the patient's chronotype is drawn from the readers' grid CHRONO
    (with their normal weights) instead of a continuous normal."""
    x = w.sample(1, reg, rng)
    wt = np.exp(-0.5 * (w.CHRONO / w.SD_CHRONO) ** 2)
    base = float(rng.choice(w.CHRONO, p=wt / wt.sum()))
    t = x["T"][:, None] - w.LAG[None]
    noise_c = x["cort"] - w.cortisol(t + x["chrono"][:, None])          # keep the record's own noise
    noise_t = x["temp"] - w.temperature(t + x["chrono_t"][:, None])
    x["chrono"], x["chrono_t"] = np.array([base + reg.jet_lag]), np.array([base + w.DESYNC * reg.jet_lag])
    x["cort"] = w.cortisol(t + x["chrono"][:, None]) + noise_c
    x["temp"] = w.temperature(t + x["chrono_t"][:, None]) + noise_t
    return x


def minimax_time_of_day(world: int, n_per_kind: int = 1500, draws: int = 20000, seed: int = 4242):
    """The regret no policy can avoid, bracketed, in the ideal readers' own (discretised) model of the world.
    For any prior lam over the six kinds of break, the Bayes reader of lam minimises the lam-weighted regret, so that
    weighted regret is a LOWER bound on every policy's worst regret over the kinds; the worst regret of the best
    Bayes reader found is an UPPER bound. Regret is against the reader told the exact break, as in the gate. Priors
    are chosen on half of the records and scored on the other half. The posterior is linear in lam, so each prior
    costs one matrix product."""
    w.set_world(world)
    rng = np.random.default_rng(seed)
    kinds = [k for k, _ in w.TRAIN_FAMILY]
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
            J = _kind_logliks({k: v[c0:c0 + 250] for k, v in x.items()}) + lp0[None, None]
            logB.append(logsumexp(J, 2))
            logA.append(logsumexp(np.where(inw[None, None], J, -np.inf), 2))
    logA, logB = np.concatenate(logA), np.concatenate(logB)
    aware_ok, truth, kind_id = np.concatenate(aware_ok), np.concatenate(truth), np.concatenate(kind_id)
    m = logB.max(1, keepdims=True)
    A, B = np.exp(logA - m), np.exp(logB - m)                       # P(in | x, lam) = lam.A / lam.B
    half = np.arange(len(truth)) % 2 == 0

    def regrets(lams, idx):                                         # (L, 6) regret of each prior's reader, by kind
        ok = ((lams @ A[idx].T) / (lams @ B[idx].T) > 0.5) == truth[idx][None]
        k = kind_id[idx]
        return np.stack([100 * (aware_ok[idx][k == i].mean() - ok[:, k == i].mean(1)) for i in range(len(kinds))], 1)

    train = np.array([q for _, q in w.TRAIN_FAMILY])
    cands = np.vstack([train, np.random.default_rng(seed + 1).dirichlet(np.ones(len(kinds)), draws)])
    R_ = np.vstack([regrets(cands[i:i + 1000], half) for i in range(0, len(cands), 1000)])
    lo = cands[np.argmax((cands * R_).sum(1))]
    up = cands[np.argmin(R_.max(1))]
    near = lambda c: np.random.default_rng(seed + 2).dirichlet(200 * c + 0.2, 5000)    # refine around the best
    c2 = np.vstack([near(lo), near(up)])
    R2 = np.vstack([regrets(c2[i:i + 1000], half) for i in range(0, len(c2), 1000)])
    allc, allR = np.vstack([cands, c2]), np.vstack([R_, R2])
    lo = allc[np.argmax((allc * allR).sum(1))]
    up = allc[np.argmin(allR.max(1))]
    r_lo, r_up, r_tr = (regrets(c[None], ~half)[0] for c in (lo, up, train))
    w.set_world(2)
    return {"lower_bound_points": round(float(lo @ r_lo), 1),
            "upper_bound_points": round(float(r_up.max()), 1),
            "training_prior_worst_points": round(float(r_tr.max()), 1),
            "training_prior_regret_by_kind": dict(zip(kinds, np.round(r_tr, 1).tolist())),
            "least_favourable_prior": dict(zip(kinds, np.round(lo, 3).tolist())),
            "best_prior": dict(zip(kinds, np.round(up, 3).tolist())),
            "regret_by_kind_at_best_prior": dict(zip(kinds, np.round(r_up, 1).tolist())),
            "records_per_kind": n_per_kind, "priors_tried": len(allc)}


def main(path: str):
    w.set_world(2)
    model = P.build_model()
    model.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
    model.eval()
    world2_checks(model)
    OUT["lower_bounds"] = {"world 1, server shifted vs patient jet-lagged": bound_time_of_day(1),
                           "world 2, server shifted vs patient jet-lagged": bound_time_of_day(2),
                           "kidney, one visit, exact stage, diet vs steroids": bound_kidney(),
                           "world 1, minimax over priors": minimax_time_of_day(1),
                           "world 2, minimax over priors": minimax_time_of_day(2)}
    json.dump(OUT, open(HERE / "ward_checks.json", "w"), indent=1)
    print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "checkpoints/ward/state.pt")
