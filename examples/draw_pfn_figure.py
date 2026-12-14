"""
Draws the Experiment 1 figure from a PFN run (numpy and matplotlib only; no torch needed).

    python examples/draw_pfn_figure.py RUN_FOLDER [OUT.png]

RUN_FOLDER is what `modal volume get lcw-results pfn/RUN` downloaded (it holds seed*/eval.npz). With several seeds the
learned points are seed means with SD error bars. Default output: docs/pfn_heads.png.
    a, b  excess NLL of each per-event head over the order-first joint head vs noise ratio r, for 2 and 8 events;
          lines are the exact posterior's total correlations (Propositions 1 and 2)
    c     crossover vs chain length, learned points on the closed-form curve rising towards sqrt 2
    d     downstream anchor: the delay head's excess grows with ln(tau / sigma_anchor), the clock head's stays flat
          (Proposition 3)
"""
import glob
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds.pfn_theory import _sel, learned_crossover, theory_crossover, theory_gaps  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
CLOCK, DELAY = "#0072B2", "#E69F00"


def binned(x, y, e):
    return np.array([np.mean(y[(x >= a) & (x < b)]) if np.any((x >= a) & (x < b)) else np.nan
                     for a, b in zip(e[:-1], e[1:])])


def pts(ax, x, per_seed, c):
    m = np.nanmean(per_seed, 0)
    sd = np.nanstd(per_seed, 0, ddof=1) if len(per_seed) > 1 else None
    ax.errorbar(x, m, yerr=sd, fmt="o", ms=3.5, color=c, mec="white", mew=0.5, lw=0.8, capsize=0, zorder=3)


def letter(ax, s):
    ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def main(run, out):
    evs = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(run, "**", "eval.npz"), recursive=True))]
    if not evs:
        sys.exit(f"no eval.npz under {run}")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw=dict(hspace=0.62, wspace=0.3))
    edges = np.exp(np.linspace(math.log(0.1), math.log(5.0), 13))
    mids = np.sqrt(edges[:-1] * edges[1:])
    rg = np.exp(np.linspace(math.log(0.1), math.log(5.0), 200))

    for ax, N, lab, top in [(axs[0, 0], 2, "a", 0.44), (axs[0, 1], 8, "b", 4.4)]:
        tc, td = theory_gaps(N, rg)
        ax.plot(rg, tc, color=CLOCK, lw=1.2)
        ax.plot(rg, td, color=DELAY, lw=1.2)
        for k, c in (("clock", CLOCK), ("delay", DELAY)):
            pts(ax, mids, np.array([binned(ev["r"][_sel(ev, N, "gauss", "none")],
                                           (ev[f"nll_{k}"] - ev["nll_joint"])[_sel(ev, N, "gauss", "none")], edges)
                                    for ev in evs]), c)
        xc = theory_crossover(N)
        ax.axvline(xc, color="0.6", lw=0.7, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 1, 3])
        ax.set_xticklabels(["0.1", "0.3", "1", "3"])
        ax.set_xlim(0.085, 5.8)
        ax.set_ylim(-0.07 * top, top)
        ax.set_xlabel("clock noise / delay spread, r = σ/τ")
        ax.set_ylabel("excess NLL (nats)")
        ax.text(xc * 1.07, 0.93 * top, "σ = τ" if N == 2 else "σ = 1.30τ", color="0.4", fontsize=7, ha="left",
                va="center")
        letter(ax, lab)
    axs[0, 0].text(0.1, 0.93 * 0.44, "delay head", color=DELAY, fontsize=8, va="center")
    axs[0, 0].text(5.6, 0.93 * 0.44, "clock head", color=CLOCK, fontsize=8, va="center", ha="right")
    axs[0, 0].set_title("2 events: each head fails on one side")
    axs[0, 1].set_title("8 events: the crossover moves up")

    ax = axs[1, 0]
    Ns = [2, 3, 4, 5, 6, 8, 10, 14, 20, 30, 50, 100, 200]
    ax.plot(Ns, [theory_crossover(n) for n in Ns], color="0.2", lw=1.2)
    ax.axhline(math.sqrt(2), color="0.6", lw=0.7, ls=":")
    ax.text(200, math.sqrt(2) + 0.012, "√2", color="0.4", fontsize=7, ha="right", va="bottom")
    lc = np.array([[learned_crossover(ev["r"][_sel(ev, n, "gauss", "none")],
                                      (ev["nll_clock"] - ev["nll_exact"])[_sel(ev, n, "gauss", "none")],
                                      (ev["nll_delay"] - ev["nll_exact"])[_sel(ev, n, "gauss", "none")])
                    for n in (2, 3, 5, 8)] for ev in evs])
    pts(ax, [2, 3, 5, 8], lc, "black")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("events in the causal chain")
    ax.set_ylabel("crossover, σ*/τ")
    ax.set_ylim(0.95, 1.47)
    ax.text(190, 1.0, "line: theory   dots: learned", fontsize=7, color="0.3", ha="right")
    ax.set_title("The crossover climbs towards √2")
    letter(ax, "c")

    ax = axs[1, 1]
    xe = np.linspace(math.log(1 / 3e-2), math.log(1 / 1e-3), 7)
    xm = 0.5 * (xe[:-1] + xe[1:])
    for k, c in (("clock", CLOCK), ("delay", DELAY)):
        sel = [_sel(ev, None, "gauss", "last") for ev in evs]
        th = np.nanmean([binned(np.log(1 / ev["anchor_ratio"][s]), ev[f"tc_{k}"][s], xe)
                         for ev, s in zip(evs, sel)], 0)
        ax.plot(xm, th, color=c, lw=1.2)
        pts(ax, xm, np.array([binned(np.log(1 / ev["anchor_ratio"][s]), (ev[f"nll_{k}"] - ev["nll_joint"])[s], xe)
                              for ev, s in zip(evs, sel)]), c)
    ax.set_xlabel("anchor sharpness, ln(τ / σ_anchor)")
    ax.set_ylabel("excess NLL (nats)")
    ax.text(xm[0], 2.6, "delay head", color=DELAY, fontsize=8)
    ax.text(xm[0], 0.85, "clock head", color=CLOCK, fontsize=8)
    ax.margins(x=0.05, y=0.08)
    ax.set_title("A sharp last clock breaks the delay head")
    letter(ax, "d")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out, "| learned crossovers (2, 3, 5, 8 events), mean over seeds:", np.round(np.nanmean(lc, 0), 3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".",
         sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "docs" / "pfn_heads.png"))
