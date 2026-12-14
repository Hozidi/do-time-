"""
Figure for the kidney extension (docs/kidney_time.png), about disease stage:
  a  a patient on a trimethoprim course: the creatinine clock breaks, the stage does not;
  b  a patient with an acute injury: the stage really changes;
  c  share of visits whose KDIGO stage (G1 to G5) is right, by kind of patient, over three seeds;
  d  progression calls behind the agent told the break (the gate is 3 points).

    python examples/draw_kidney_time.py AGENT_DIR

AGENT_DIR holds kidney_agent_{0,1,2}.pt (seed 0) as saved by the training run; seed results are read from
results_kidney_time.json and results_kidney_time_seeds.json at the repository root.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import kidney_time as KT
from causal_worlds import kidney_world as KW

NAMES = ["aware doctor (knows the intervention)", "trained across interventions", "trained without clock breaks"]
COLS = {"CKD-EPI creatinine": "#8a8a8a", NAMES[2]: "#7f9bb8", NAMES[1]: "#c2410c", NAMES[0]: "#3d3d3d"}
LABELS = {"CKD-EPI creatinine": "CKD-EPI 2021 creatinine (in clinical use)", NAMES[2]: "agent trained without clock breaks",
          NAMES[1]: "agent trained across interventions", NAMES[0]: "agent told the break (reference)"}
BANDS = [(90, "G1 / G2"), (60, "G2 / G3a"), (45, "G3a / G3b"), (30, "G3b / G4"), (15, "G4 / G5")]


def main(agent_dir: str):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    p = KW.calibrate(np.random.default_rng(0), n=8000)

    def load(i):
        ck = torch.load(f"{agent_dir}/kidney_agent_{i}.pt", weights_only=False)
        x0 = KT.sample(2, "normal", np.random.default_rng(0), p)
        m = KT.build_agent(KT.features(x0, aware=(i == 0)).shape[-1]); m.load_state_dict(ck["state"]); m.eval()
        return m, ck["norm"]
    agents = {NAMES[i]: load(i) for i in range(3)}
    s0 = json.load(open(ROOT / "results_kidney_time.json"))["rows"]
    s12 = json.load(open(ROOT / "results_kidney_time_seeds.json"))
    rows = [s0, s12["1"], s12["2"]]
    per_seed = lambda nm, k, m: np.array([r[k][nm][m] for r in rows])
    gate = {nm: {k: per_seed(NAMES[0], k, "progression_acc") - per_seed(nm, k, "progression_acc") for k in KT.KINDS}
            for nm in NAMES[1:]}
    st = KW.stage

    def find(kind, want, seed):
        rng = np.random.default_rng(seed)
        for _ in range(400):
            x = KT.sample(256, kind, rng, p)
            lab = KT.lab_egfr(x)["CKD-EPI creatinine"]
            est = {nm: KT.agent_estimate(m, nr, x, aware=False) for nm, (m, nr) in agents.items() if nm != NAMES[0]}
            for i in range(256):
                if want(x, lab, est, i):
                    return {k: v[i:i + 1] for k, v in x.items()}, lab[i], {nm: e[i] for nm, e in est.items()}

    def tmp_ok(x, lab, est, i):     # display only: the equation's stage is wrong only inside the course
        ts, ls, rs = st(x["gfr"][i]), st(lab[i]), st(est[NAMES[1]][i])
        pre = x["t"][i] < x["t_event"][i]; act = x["active"][i]
        return (x["event_days"][i] >= 18 and pre.sum() >= 3 and act.sum() >= 1 and np.all(ls[pre] == ts[pre])
                and np.all(ls[act] > ts[act]) and np.all(rs == ts)
                and np.all(np.abs(est[NAMES[1]][i] / x["gfr"][i] - 1) < 0.1) and 25 < x["gfr"][i, 0] < 70)

    def inj_ok(x, lab, est, i):     # display only: the stage really worsens
        ts, rs = st(x["gfr"][i]), st(est[NAMES[1]][i])
        pre = x["t"][i] < x["t_event"][i]
        return (pre.sum() >= 3 and ts[-1] - ts[0] >= 1 and np.all(rs == ts)
                and np.all(np.abs(est[NAMES[1]][i] / x["gfr"][i] - 1) < 0.1) and 30 < x["gfr"][i, 0] < 80)

    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.42)
    cases = ((find("trimethoprim", tmp_ok, 21), "Trimethoprim: clock breaks, stage stays", "course"),
             (find("injury", inj_ok, 22), "Acute injury: stage really changes", "injury"))
    for j, (case, title, shade) in enumerate(cases):
        ax = fig.add_subplot(gs[0, j]); x, lab, est = case
        t = x["t"][0]; t0, dd = x["t_event"][0], x["event_days"][0]
        allv = np.concatenate([x["gfr"][0], lab, est[NAMES[1]], est[NAMES[2]]])
        lo, hi = max(0, allv.min() - 8), allv.max() + 8
        for a_, nm_ in BANDS:
            if lo < a_ < hi:
                ax.axhline(a_, color="#cfcfcf", lw=0.8, zorder=0)
                ax.text(545, a_ + 0.6, nm_, ha="right", va="bottom", fontsize=7, color="#6B6B6B")
        ax.axvspan(t0, t0 + dd, color="#f2e6d8", lw=0, zorder=0)
        ax.plot(t, x["gfr"][0], "-o", color="black", ms=3.5, lw=1.6, label="true GFR", zorder=4)
        ax.plot(t, lab, ":s", color=COLS["CKD-EPI creatinine"], ms=3.5, lw=1.4, label=LABELS["CKD-EPI creatinine"])
        ax.plot(t, est[NAMES[2]], "--^", color=COLS[NAMES[2]], ms=3.5, lw=1.3, label=LABELS[NAMES[2]])
        ax.plot(t, est[NAMES[1]], "-D", color=COLS[NAMES[1]], ms=3.2, lw=1.8, label=LABELS[NAMES[1]], zorder=5)
        ax.set_ylim(lo, hi); ax.set_xlim(-15, 550)
        ax.text(t0 + dd / 2, lo + 0.04 * (hi - lo), shade, ha="center", va="bottom", fontsize=7, color="#6B6B6B")
        ax.set_title(title, loc="left"); ax.set_xlabel("Day of follow-up"); ax.set_ylabel("GFR (mL/min/1.73 m²)")
        ax.text(-0.2, 1.02, "ab"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="none", mfc="white", mec=COLS[NAMES[0]])); l.append(LABELS[NAMES[0]])
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06), handlelength=2.6)
    kinds = list(KT.KINDS); xs = np.arange(len(kinds)); ticks = ["normal", "injury", "trimeth.", "steroids", "diet"]
    ax = fig.add_subplot(gs[1, 0])
    for off, nm, mk in ((-0.24, "CKD-EPI creatinine", "s"), (-0.08, NAMES[2], "^"), (0.08, NAMES[1], "D"),
                        (0.24, NAMES[0], "o")):
        v = (np.array([[s0[k][nm]["stage"]] * 3 for k in kinds]) if nm == "CKD-EPI creatinine"
             else np.array([per_seed(nm, k, "stage") for k in kinds]))
        ax.vlines(xs + off, v.min(1), v.max(1), color=COLS[nm], lw=1.2)
        ax.plot(xs + off, v.mean(1), mk, color=COLS[nm], ms=4.3, ls="none",
                mfc=("white" if nm == NAMES[0] else COLS[nm]))
    ax.set_xticks(xs, ticks); ax.set_ylabel("Stage right (% of visits)")
    ax.set_title("Stage G1 to G5, by kind of patient", loc="left"); ax.margins(x=0.06)
    ax.text(-0.2, 1.02, "c", transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax = fig.add_subplot(gs[1, 1])
    for off, nm, mk in ((-0.12, NAMES[2], "^"), (0.12, NAMES[1], "D")):
        g = np.array([gate[nm][k] for k in kinds])
        ax.vlines(xs + off, g.min(1), g.max(1), color=COLS[nm], lw=1.2)
        ax.plot(xs + off, g.mean(1), mk, color=COLS[nm], ms=4.5, ls="none")
    ax.axhline(3, color="#6B6B6B", ls=(0, (6, 4)), lw=1.2)
    ax.text(len(kinds) - 0.5, 3.25, "gate: 3 points", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    ax.set_xticks(xs, ticks); ax.set_ylabel("Points behind the reference")
    ax.set_title("Certification: progression calls", loc="left"); ax.margins(x=0.08)
    ax.text(-0.2, 1.02, "d", transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(ROOT / "docs" / "kidney_time.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
