"""
Tables for Experiment 1 from a finished PFN run (numpy and pandas only; no torch needed).

    modal volume get lcw-results pfn/RUN
    python examples/analyse_pfn.py RUN_FOLDER

Prints the tables and writes them as CSV files in RUN_FOLDER/tables/:
    crossover.csv     where the clock and delay heads swap places, learned vs theory          (Proposition 2)
    gaps.csv          each head's gap to the exact posterior by noise ratio                     (Propositions 1, 2)
    chain_length.csv  theory crossover from 2 to 200 events, towards sqrt 2, beside the learned points
    bridge.csv        downstream anchor: gaps by ln(tau / sigma_a), learned vs theory           (Proposition 3)
    order.csv         positive, skewed delays: order violations next to marginal CRPS, by noise (Prop. 1)
    skew.csv          crossover in units of the delay SD, for each delay law
Learned numbers are means over seeds, with the SD across seeds when there are several.
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from causal_worlds.pfn_theory import FAMILIES, LENGTHS, _sel, learned_crossover, theory_crossover  # noqa: E402


def load(run):
    files = sorted(glob.glob(os.path.join(run, "**", "eval.npz"), recursive=True))
    if not files:
        sys.exit(f"no eval.npz found under {run}")
    return {os.path.basename(os.path.dirname(f)): dict(np.load(f)) for f in files}


def ms(vals, nd=3):
    v = np.array([x for x in vals if not np.isnan(x)], float)
    if not len(v):
        return "n/a"
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def binned(x, y, edges):
    return np.array([np.mean(y[(x >= a) & (x < b)]) if np.any((x >= a) & (x < b)) else np.nan
                     for a, b in zip(edges[:-1], edges[1:])])


def main(run):
    evs = load(run)
    tables = {}
    gap = lambda ev, k: ev[f"nll_{k}"] - ev["nll_exact"]

    rows = []                                                        # crossover, no anchor and anchor on event 1
    for anchor in ("none", "first"):
        for N in LENGTHS:
            sel = {s: _sel(ev, N, "gauss", anchor) for s, ev in evs.items()}
            if not any(m.any() for m in sel.values()):
                continue
            per = [learned_crossover(ev["r"][sel[s]], gap(ev, "clock")[sel[s]], gap(ev, "delay")[sel[s]])
                   for s, ev in evs.items()]
            rows.append(dict(anchor=anchor, events=N, theory=round(theory_crossover(N, anchor), 3), learned=ms(per),
                             joint_gap_to_exact=ms([gap(ev, "joint")[sel[s]].mean() for s, ev in evs.items()])))
    tables["crossover"] = pd.DataFrame(rows)

    edges = np.exp(np.linspace(math.log(0.1), math.log(5.0), 9))     # gaps by noise ratio
    rows = []
    for N in LENGTHS:
        sel = {s: _sel(ev, N, "gauss", "none") for s, ev in evs.items()}
        if not any(m.any() for m in sel.values()):
            continue
        b = {k: np.array([binned(ev["r"][sel[s]], gap(ev, k)[sel[s]], edges) for s, ev in evs.items()])
             for k in ("clock", "delay", "joint")}
        th = {k: np.nanmean([binned(ev["r"][sel[s]], ev[f"tc_{k}"][sel[s]], edges) for s, ev in evs.items()], 0)
              for k in ("clock", "delay")}
        for i in range(len(edges) - 1):
            rows.append(dict(events=N, r_bin=f"{edges[i]:.2f}-{edges[i + 1]:.2f}",
                             clock_learned=ms(b["clock"][:, i]), clock_theory=round(th["clock"][i], 3),
                             delay_learned=ms(b["delay"][:, i]), delay_theory=round(th["delay"][i], 3),
                             joint_learned=ms(b["joint"][:, i])))
    tables["gaps"] = pd.DataFrame(rows)

    learned = {r["events"]: r["learned"] for r in tables["crossover"].to_dict("records") if r["anchor"] == "none"}
    tables["chain_length"] = pd.DataFrame([dict(events=N, theory=round(theory_crossover(N), 3),
                                                learned=learned.get(N, ""))
                                           for N in (2, 3, 4, 5, 6, 8, 10, 20, 50, 100, 200)] +
                                          [dict(events="limit", theory=round(math.sqrt(2), 3), learned="")])

    xe = np.linspace(math.log(1 / 3e-2), math.log(1 / 1e-3), 7)       # bridge: anchor on the last event
    rows, slopes = [], {k: [] for k in ("clock", "delay", "joint", "theory_delay")}
    for s, ev in evs.items():
        m = _sel(ev, None, "gauss", "last")
        if m.sum() < 3:
            continue
        x = np.log(1 / ev["anchor_ratio"][m])
        for k in ("clock", "delay", "joint"):
            slopes[k].append(np.polyfit(x, gap(ev, k)[m], 1)[0])
        slopes["theory_delay"].append(np.polyfit(x, ev["tc_delay"][m], 1)[0])
    if slopes["delay"]:
        for i in range(len(xe) - 1):
            cell = {}
            for k in ("clock", "delay", "joint"):
                cell[k] = [binned(np.log(1 / ev["anchor_ratio"][_sel(ev, None, "gauss", "last")]),
                                  gap(ev, k)[_sel(ev, None, "gauss", "last")], xe[i:i + 2])[0] for ev in evs.values()]
            th = [binned(np.log(1 / ev["anchor_ratio"][_sel(ev, None, "gauss", "last")]),
                         ev["tc_delay"][_sel(ev, None, "gauss", "last")], xe[i:i + 2])[0] for ev in evs.values()]
            rows.append(dict(ln_tau_over_sigma_a=f"{xe[i]:.1f}-{xe[i + 1]:.1f}", clock_learned=ms(cell["clock"]),
                             delay_learned=ms(cell["delay"]), delay_theory=ms(th), joint_learned=ms(cell["joint"])))
        rows.append(dict(ln_tau_over_sigma_a="slope", clock_learned=ms(slopes["clock"]),
                         delay_learned=ms(slopes["delay"]), delay_theory=ms(slopes["theory_delay"]),
                         joint_learned=ms(slopes["joint"])))
    tables["bridge"] = pd.DataFrame(rows)

    rows = []                                                        # order violations vs marginal CRPS
    redges = np.exp(np.linspace(math.log(0.1), math.log(5.0), 7))    # across the whole noise range, so nothing
    for fam in FAMILIES[1:]:                                         # is picked: low noise is shown too
        for lo, hi in list(zip(redges[:-1], redges[1:])) + [(0.1, 5.0 + 1e-9)]:
            sel = {s: _sel(ev, None, fam, "none") & (ev["N"] >= 3) & (ev["r"] >= lo) & (ev["r"] < hi)
                   for s, ev in evs.items()}
            if not any(m.any() for m in sel.values()):
                continue
            row = dict(delays=fam, r_bin="all" if hi > 5 else f"{lo:.2f}-{hi:.2f}")
            for k in ("clock", "delay", "joint"):
                row[f"violations_{k}"] = ms([ev[f"viol_{k}"][sel[s]].mean() for s, ev in evs.items()])
            for k in ("clock", "delay", "joint"):
                row[f"crps_{k}"] = ms([ev[f"crps_{k}"][sel[s]].mean() for s, ev in evs.items()], 4)
            rows.append(row)
    tables["order"] = pd.DataFrame(rows)

    rows = []                                                        # crossover under skew, in delay-SD units
    for fam in FAMILIES:
        for N in LENGTHS:
            sel = {s: _sel(ev, N, fam, "none") for s, ev in evs.items()}
            if not any(m.any() for m in sel.values()):
                continue
            per = [learned_crossover(ev["r"][sel[s]], ev["nll_clock"][sel[s]], ev["nll_delay"][sel[s]])
                   for s, ev in evs.items()]
            rows.append(dict(delays=fam, events=N, learned=ms(per),
                             gaussian_theory=round(theory_crossover(N), 3)))
    tables["skew"] = pd.DataFrame(rows)

    os.makedirs(os.path.join(run, "tables"), exist_ok=True)
    pd.set_option("display.width", 200)
    print(f"{len(evs)} seed(s): {', '.join(evs)}")
    for name, df in tables.items():
        df.to_csv(os.path.join(run, "tables", f"{name}.csv"), index=False)
        print(f"\n== {name} ==\n{df.to_string(index=False) if len(df) else '(no data for this table)'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
