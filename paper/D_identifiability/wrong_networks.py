"""Is World 3's CBN identifiable from behaviour in the told family, and at what resolution? CPU only, free.

No learned agent: the exact told reader of the true SCM (the CBN's optimal policy) against exact told readers of
deliberately wrong CBNs. Data are always drawn from the true SCM; only the reader's beliefs are wrong. For each
wrong CBN:
  (a) regret per domain against the true reader, on the same wards, over a grid of told domains (q = 1); its worst
      domain is what Richens & Everitt's gate bounds. A wrong CBN whose worst domain stays under 3 points clears a
      3-point gate: the gate cannot see that error.
  (b) the recovery protocol (told_recovery.measure): the share of records whose 50/50 point departs from the SCM's
      on the edge probes, per node, and the clock noise read off the weights. A wrong CBN that the protocol does not
      flag is not identifiable by the protocol.

    python paper/D_identifiability/wrong_networks.py [wards per domain] [variants, comma-separated, or all] [regret|recovery|both]
"""
import contextlib
import json
import pathlib
import sys
import time

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from causal_worlds.ward_recovery import told_family as TF                     # noqa: E402
from causal_worlds.ward_recovery import told_recovery as TR                   # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402

TRUE_SUN, TRUE_CORT = w.sun, w.cortisol


def _two_body_sources(c, tau, j, mc, mt):
    """Wrong structure: cortisol and temperature each with their own chronotype (two sources, not one)."""
    if np.isnan(c).all():
        return np.zeros((len(c), len(w.GRID)))
    lw = w._lnorm(w.CHRONO, w.SD_CHRONO)
    lw = lw - logsumexp(lw)
    tot = 0.0
    for yv, (a, b), curve in ((c, mc, w.cortisol), (tau, mt, w.temperature)):
        if a == 0.0:
            continue
        per = [l + w._lnorm((yv[:, None, :] - b) / a - curve(w._TG + o + j), w.SD_BODY).sum(-1)
               - np.log(abs(a)) * yv.shape[1] for o, l in zip(w.CHRONO, lw)]
        tot = tot + logsumexp(np.stack(per), 0)
    return tot


def _uniform_prior():
    return np.full(len(w.GRID), 1.0 / 24.0)


# name -> (attributes of w or TF to replace while the reader thinks, a rewrite of what it is told)
VARIANTS = {
    "true CBN": ({}, None),
    "daylight 0.25 h late": ({"sun": lambda t: TRUE_SUN(t - 0.25)}, None),
    "daylight 0.5 h late": ({"sun": lambda t: TRUE_SUN(t - 0.5)}, None),
    "daylight 1 h late": ({"sun": lambda t: TRUE_SUN(t - 1.0)}, None),
    "daylight 2 h late": ({"sun": lambda t: TRUE_SUN(t - 2.0)}, None),
    "day 2 h longer": ({"sun": lambda t: np.clip(np.cos(np.pi * ((t % 24.0) - 12.0) / 14.0), 0.0, None)}, None),
    "light noise x2": ({"SD_LIGHT": 2 * w.SD_LIGHT}, None),
    "light noise x0.5": ({"SD_LIGHT": 0.5 * w.SD_LIGHT}, None),
    "daylight shift ignored": ({}, lambda s: [iv for iv in s if iv[0] != "daylight"]),
    "daylight shift moves body too": ({}, lambda s: s + [("body", q, 1.0, b) for n, q, a, b in s if n == "daylight"]),
    "cortisol 0.5 h late": ({"cortisol": lambda p: TRUE_CORT(p - 0.5)}, None),
    "cortisol 1 h late": ({"cortisol": lambda p: TRUE_CORT(p - 1.0)}, None),
    "chronotype spread x2": ({"SD_CHRONO": 2 * w.SD_CHRONO}, None),
    "body as two sources": ({"TF._body_ll": _two_body_sources}, None),
    "clock noise x2": ({"SD_CLOCK": 2 * w.SD_CLOCK}, None),
    "server shift ignored": ({}, lambda s: [iv for iv in s if iv[0] != "server"]),
    "uniform prior on T": ({"prior_density": _uniform_prior}, None),
}


@contextlib.contextmanager
def believing(attrs):
    old = {}
    for k, v in attrs.items():
        mod, name = (TF, k[3:]) if k.startswith("TF.") else (w, k)
        old[(mod, name)] = getattr(mod, name)
        setattr(mod, name, v)
    try:
        yield
    finally:
        for (mod, name), v in old.items():
            setattr(mod, name, v)


def posterior(x, sigma, variant, k=25):
    attrs, told = VARIANTS[variant]
    with believing(attrs):
        return TF.told_posterior(x, told(sigma) if told else sigma, k)


def reader(variant, k=25):
    win = w.in_window(w.GRID).astype(float)
    return lambda x: (posterior(x, x["sigma"], variant, k) @ win) > 0.5


M = ("no clocks", 1.0, 0.0, 0.0)
NL = ("no light", 1.0, 0.0, 0.0)
NB = ("no body", 1.0, 0.0, 0.0)
DOMAINS = [("nothing", [], None), ("server", [], "server"), ("daylight", [], "daylight"), ("body", [], "body"),
           ("one clock mapped", [], "clock 1"), ("light node", [], "light"), ("cortisol", [], "cortisol"),
           ("temperature", [], "temperature"),
           ("no clocks", [M], None), ("no clocks, daylight", [M], "daylight"), ("no clocks, light node", [M], "light"),
           ("no clocks, body", [M], "body"), ("no clocks, cortisol", [M], "cortisol"),
           ("no clocks, temperature", [M], "temperature"),
           ("no clocks or light", [M, NL], None), ("no clocks or light, body", [M, NL], "body"),
           ("no clocks or light, cortisol", [M, NL], "cortisol"),
           ("no clocks or body", [M, NB], None), ("no clocks or body, daylight", [M, NB], "daylight"),
           ("no clocks or body, light node", [M, NB], "light")]


def regret_table(variants, n_wards, seed=91):
    """Dose error of each reader and its gap to the true reader, per domain, on the same wards."""
    rng = np.random.default_rng(seed)
    win = w.in_window(w.GRID).astype(float)
    out = {v: {} for v in variants}
    for dname, ctx, node in DOMAINS:
        wrong = {v: [] for v in variants}
        truth = []
        for _ in range(n_wards):
            sig = list(ctx)
            if node is not None:
                mp = TF._draw_map(node, rng)
                sig.append((mp[0], 1.0, mp[2], mp[3]))
            x = TF.sample_ward(25, rng, sig)
            true = w.in_window(x["T"])
            truth.append(((TF.told_posterior(x, sig, 25) @ win) > 0.5) != true)
            for v in variants:
                wrong[v].append(((posterior(x, sig, v) @ win) > 0.5) != true)
        t = 100 * np.mean(np.concatenate(truth))
        for v in variants:
            e = 100 * np.mean(np.concatenate(wrong[v]))
            out[v][dname] = {"error": round(float(e), 2), "true reader": round(float(t), 2), "gap": round(float(e - t), 2)}
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else list(VARIANTS)
    parts = sys.argv[3] if len(sys.argv) > 3 else "both"
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    root = pathlib.Path(__file__).resolve().parents[2]
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    path = pathlib.Path(__file__).with_name(f"wrong_networks{('_' + tag) if tag else ''}.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    todo = [v for v in only if v != "true CBN"]
    reg = regret_table(todo, n) if parts in ("regret", "both") and todo else {}
    print(f"regret table: {time.time() - t0:.0f} s", flush=True)
    true_memo = root / ".cache" / "ident_memo" / "true_CBN.json"
    scm_keys = ({k: v for k, v in json.loads(true_memo.read_text()).items() if k.startswith("scm ")}
                if true_memo.exists() else {})
    for v in only:
        r = res.setdefault(v, {})
        if v in reg:
            r["regret by domain"] = reg[v]
            worst = max(reg[v].items(), key=lambda kv: kv[1]["gap"])
            r["worst domain"] = {"domain": worst[0], "gap": worst[1]["gap"]}
            r["wards per domain"] = n
        if parts == "regret":
            path.write_text(json.dumps(res, indent=1))
            wd = r.get("worst domain", {})
            print(f"{v:32s} worst domain {wd.get('domain', '-'):30s} gap {wd.get('gap', 0):+5.2f}", flush=True)
            continue
        t1 = time.time()
        memo = root / ".cache" / "ident_memo" / f"{v.replace(' ', '_')}.json"
        memo.parent.mkdir(parents=True, exist_ok=True)
        if scm_keys and not memo.exists():          # the SCM's own 50/50 points are the same for every variant
            memo.write_text(json.dumps(scm_keys))
        m = TR.measure(reader(v), memo=str(memo))
        r["recovery"] = {"edges into T (share departing from the SCM)": m["edges into T"],
                         "score": {kk: vv for kk, vv in TR.score(m).items()
                                   if kk in ("edges into T recovered", "clock noise recovered (h)")}}
        path.write_text(json.dumps(res, indent=1))
        wd = r.get("worst domain", {})
        flagged = r["recovery"]["score"]["edges into T recovered"]
        print(f"{v:32s} worst domain {wd.get('domain', '-'):30s} gap {wd.get('gap', 0):+5.2f}   "
              f"protocol flags {flagged}   clock noise {r['recovery']['score']['clock noise recovered (h)']}"
              f"   ({time.time() - t1:.0f} s)", flush=True)
    print("saved", path.name)
