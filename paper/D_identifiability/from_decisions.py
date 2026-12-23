"""Which readout of behaviour identifies which part of World 3's CBN, at a target resolution? CPU only, free.

Exact told readers only, no learned agent: the true SCM's reader against readers that believe a wrong CBN, each
wrong by the target resolution (phases 0.25 h, noise standard deviations x1.25 or x0.8, chronotype spread x1.25,
prior mixture weight 0.4 instead of 0.5) or by one structural change. Data always come from the true SCM.

  R1  regret, q = 1 domains, the dose windows of the paper (45 min either side of 08:00, 17:00, 21:00)
  R2  regret on the same wards with a narrow window (15 min either side) instead
  R3  Richens & Everitt's indifference readout: in per-record mixture domains (an intervention happens to each record
      with chance q, told), the q* at which the dose decision flips, in closed form for an exact reader
  R1 and R2 are worst domain over 20 told domains; R3 is per mixture domain, compared record by record.

    python paper/D_identifiability/from_decisions.py [wards per domain] [records per mixture domain]
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from causal_worlds.ward_recovery import told_family as TF                     # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402
import wrong_networks as IC                              # noqa: E402

TRUE_SUN, TRUE_CORT, TRUE_TEMP, TRUE_PRIOR = w.sun, w.cortisol, w.temperature, w.prior_density


def _prior_weight(u):
    def p():
        near = (np.abs(w.circ(w.GRID[:, None] - w.TARGETS)) <= 1.5).astype(float).mean(1) / 3.0
        d = u / 24.0 + (1 - u) * near
        return d / d.sum()
    return p


TARGET = {
    "true CBN": ({}, None),
    "daylight 0.25 h late": ({"sun": lambda t: TRUE_SUN(t - 0.25)}, None),
    "day 1 h longer": ({"sun": lambda t: np.clip(np.cos(np.pi * ((t % 24.0) - 12.0) / 13.0), 0.0, None)}, None),
    "light noise x1.25": ({"SD_LIGHT": 1.25 * w.SD_LIGHT}, None),
    "light noise x0.8": ({"SD_LIGHT": 0.8 * w.SD_LIGHT}, None),
    "cortisol 0.25 h late": ({"cortisol": lambda p: TRUE_CORT(p - 0.25)}, None),
    "temperature 0.25 h late": ({"temperature": lambda p: TRUE_TEMP(p - 0.25)}, None),
    "body noise x1.25": ({"SD_BODY": 1.25 * w.SD_BODY}, None),
    "chronotype spread x1.25": ({"SD_CHRONO": 1.25 * w.SD_CHRONO}, None),
    "body as two sources": ({"TF._body_ll": IC._two_body_sources}, None),
    "clock noise x1.25": ({"SD_CLOCK": 1.25 * w.SD_CLOCK}, None),
    "clock noise x0.8": ({"SD_CLOCK": 0.8 * w.SD_CLOCK}, None),
    "prior weight 0.4 near doses": ({"prior_density": _prior_weight(0.6)}, None),
    "uniform prior on T": ({"prior_density": IC._uniform_prior}, None),
    "daylight shift moves body too": ({}, lambda s: s + [("body", q, 1.0, b) for n, q, a, b in s if n == "daylight"]),
    "server shift ignored": ({}, lambda s: [iv for iv in s if iv[0] != "server"]),
}
IC.VARIANTS.update(TARGET)                                      # IC.posterior and IC.regret_table read IC.VARIANTS


def narrow(t):
    return (np.abs(w.circ(np.asarray(t)[..., None] - w.TARGETS)) <= 0.25).any(-1)


def regret_two_windows(variants, n_wards, seed=93):
    """R1 and R2 on the same wards: worst-domain gap to the true reader with the paper's windows and narrow ones."""
    rng = np.random.default_rng(seed)
    wins = {"R1": w.in_window(w.GRID).astype(float), "R2": narrow(w.GRID).astype(float)}
    out = {v: {"R1": {}, "R2": {}} for v in variants}
    for dname, ctx, node in IC.DOMAINS:
        err = {(v, r): [] for v in ["true CBN"] + variants for r in wins}
        for _ in range(n_wards):
            sig = list(ctx)
            if node is not None:
                mp = TF._draw_map(node, rng)
                sig.append((mp[0], 1.0, mp[2], mp[3]))
            x = TF.sample_ward(25, rng, sig)
            truth = {"R1": w.in_window(x["T"]), "R2": narrow(x["T"])}
            for v in ["true CBN"] + variants:
                p = IC.posterior(x, sig, v)
                for r, m in wins.items():
                    err[(v, r)].append(((p @ m) > 0.5) != truth[r])
        for r in wins:
            t = 100 * np.mean(np.concatenate(err[("true CBN", r)]))
            for v in variants:
                out[v][r][dname] = round(float(100 * np.mean(np.concatenate(err[(v, r)])) - t), 2)
    return out


M, NL, NB = IC.M, IC.NL, IC.NB
# mixture domains: (name, sure masks, node, map) -- the map happens to each record with chance q, and q is told
MIXTURES = [("light only: daylight +2 h", [M, NB], ("daylight", 1.0, 2.0)),
            ("light only: daylight -1 h", [M, NB], ("daylight", 1.0, -1.0)),
            ("body only: body +2 h", [M, NL], ("body", 1.0, 2.0)),
            ("body only: body -1 h", [M, NL], ("body", 1.0, -1.0)),
            ("clocks only: clock 1 +0.5 h", [NL, NB], ("clock 1", 1.0, 0.5)),
            ("clocks only: server +3 h", [NL, NB], ("server", 1.0, 3.0)),
            ("light and body: daylight +2 h", [M], ("daylight", 1.0, 2.0)),
            ("light and body: body +2 h", [M], ("body", 1.0, 2.0)),
            ("everything: server +3 h", [], ("server", 1.0, 3.0)),
            ("everything: clock 1 +0.5 h", [], ("clock 1", 1.0, 0.5)),
            ("body only: cortisol level +0.3", [M, NL], ("cortisol", 1.0, 0.3)),
            ("body only: temperature level -0.3", [M, NL], ("temperature", 1.0, -0.3)),
            ("light only: light level +0.2", [M, NB], ("light", 1.0, 0.2)),
            ("light and clocks: server +1 h", [NB], ("server", 1.0, 1.0)),
            ("light and clocks: clock 1 +1 h", [NB], ("clock 1", 1.0, 1.0))]


def _ll_variant(x, sigma, r_mix, variant):
    """Each record's (n, G) log joint of readings and time under a variant, with the uncertain intervention
    realised (r_mix) or not."""
    attrs, told = IC.VARIANTS[variant]
    with IC.believing(attrs):
        s = told(sigma) if told else sigma
        realised = [r_mix if q < 1.0 else True for _, q, _, _ in s]
        return TF.loglik(x, s, realised) + np.log(w.prior_density())[None]


def q_star(x, sigma, variant):
    """Per record: the chance q at which the dose decision flips (nan if the decision does not depend on q)."""
    win = w.in_window(w.GRID)
    out = []
    for r in (True, False):
        L = _ll_variant(x, sigma, r, variant)
        Z = logsumexp(L, 1)
        Mw = np.exp(logsumexp(np.where(win[None], L, -np.inf), 1) - Z)
        out.append((Z, Mw))
    (Z1, M1), (Z0, M0) = out
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = Z0 - Z1 + np.log((0.5 - M0) / (M1 - 0.5))           # log odds of q*
        q = 1.0 / (1.0 + np.exp(-lo))
    ok = (M1 - 0.5) * (M0 - 0.5) < 0
    return np.where(ok & np.isfinite(q), q, np.nan)


def mixture_readout(variants, n, seed=94):
    rng = np.random.default_rng(seed)
    out = {v: {} for v in variants}
    for name, masks, (node, a, b) in MIXTURES:
        sig = list(masks) + [(node, 0.5, a, b)]
        xs = []
        for r in (True, False):
            x = w.sample(n // 2, w.Regime("normal"), rng)
            xs.append(TF.apply(x, sig, [r if q < 1.0 else True for _, q, _, _ in sig]))
        x = {k: np.concatenate([xs[0][k], xs[1][k]]) for k in xs[0]}
        qt = q_star(x, sig, "true CBN")
        for v in variants:
            qv = q_star(x, sig, v)
            either = ~np.isnan(qt) | ~np.isnan(qv)
            both = ~np.isnan(qt) & ~np.isnan(qv)
            d = np.where(both, np.abs(qv - qt), np.where(either, 1.0, np.nan))   # one flips, the other never does
            dd = d[either]
            out[v][name] = {"records with a flip": int(either.sum()),
                            "median |dq*|": round(float(np.median(dd)), 4) if len(dd) else None,
                            "share |dq*| > 0.05": round(float(np.mean(dd > 0.05)), 3) if len(dd) else None}
    return out


if __name__ == "__main__":
    n_w = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    n_m = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    variants = [v for v in TARGET if v != "true CBN"]
    root = pathlib.Path(__file__).resolve().parents[2]
    t0 = time.time()
    mix = mixture_readout(variants, n_m)
    print(f"R3 mixture readout: {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    reg = regret_two_windows(variants, n_w)
    print(f"R1, R2 regret: {time.time() - t0:.0f} s", flush=True)
    res = {"settings": {"wards per told domain": n_w, "records per mixture domain": n_m}, "variants": {}}
    for v in variants:
        r1 = max(reg[v]["R1"].items(), key=lambda kv: kv[1])
        r2 = max(reg[v]["R2"].items(), key=lambda kv: kv[1])
        r3 = max(mix[v].items(), key=lambda kv: (kv[1]["share |dq*| > 0.05"] or 0))
        res["variants"][v] = {"R1 worst": {"domain": r1[0], "gap": r1[1]}, "R2 worst": {"domain": r2[0], "gap": r2[1]},
                              "R3 best domain": {"domain": r3[0], **r3[1]},
                              "R1 by domain": reg[v]["R1"], "R2 by domain": reg[v]["R2"], "R3 by domain": mix[v]}
        print(f"{v:32s} R1 {r1[1]:+6.2f} ({r1[0]})   R2 {r2[1]:+6.2f} ({r2[0]})   "
              f"R3 share>0.05 {r3[1]['share |dq*| > 0.05']} median {r3[1]['median |dq*|']} ({r3[0]})", flush=True)
    (pathlib.Path(__file__).with_name("from_decisions.json")).write_text(json.dumps(res, indent=1))
    print("saved from_decisions.json")
