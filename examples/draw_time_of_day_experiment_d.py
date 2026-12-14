"""Figure 3 of the report: Experiment D, learning speed and the necessity contrast (world 2).

Numbers are the gate histories and results printed by the Modal runs 20261213-025746-tod-decisions (Experiment D, its
LP-FT follow-up and the seeds run), seed 0 for the curves. Writes docs/time_of_day_experiment_d.png.

    python examples/draw_time_of_day_experiment_d.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

OUT = [0, 7680, 15360, 38400, 76800, 153600, 307200, 460800, 768000, 1152000, 1536000, 2304000, 3072000, 4608000, 6144000]
TITLES = ["Doses 8, 17, 21 h", "Doses 6, 14, 22 h", "Night shift", "Meals"]
CURVES = {  # worst gap (points) to the doctor who knows the break, over the kinds of training break; seed 0
    "scratch": [[68, 61, 36, 36, 38, 40, 27, 14.5, 8, 7, 7, 3.0, 3.0, 2.0, 2.5],
                [87, 48.5, 15.5, 15.5, 15.5, 14, 13.5, 7.5, 4.0, 5.0, 4.0, 3.5, 3.5, 1.5, 1.0],
                [85, 36, 21, 21, 14.5, 2.0, 1.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5],
                [73, 48.5, 33, 33, 30.5, 35, 12.5, 7.0, 6.5, 4.0, 4.0, 4.0, 3.0, 2.0, 1.5]],
    "te_lpft": [[35.5, 33.5, 29.0, 12.5, 5.5, 0.5, 1.0, 1.5, 1.0, 1.0, 1.5, 1.0, 0.5, 0.5, 0.0],
                [51.5, 50.0, 43.0, 15.0, 9.5, 1.5, 1.5, 1.5, 1.0, 1.5, 2.0, 1.0, 1.0, 1.0, 1.5],
                [53, 50.5, 42.0, 16.5, 4.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 0.0],
                [43.5, 40.5, 35.5, 17.5, 8.5, 1.5, 1.5, 2.5, 2.0, 1.0, 1.5, 1.5, 0.5, 0.5, 1.0]],
    "te_plain": [[35.5, 32, 24.5, 3.0, 2.5, 4.5, 6.0, 5.0, 2.0, 4.5, 3.0, 2.0, 2.0, 0.5, 1.0],
                 [51.5, 47.5, 26, 15.5, 6.5, 4.0, 5.5, 2.5, 3.0, 3.0, 2.0, 2.0, 1.5, 1.5, 1.0],
                 [53, 46, 24.5, 4.5, 1.0, 0.5, 2.5, 1.0, 2.0, 0.5, 0.5, 0.5, 1.5, 0.0, 0.0],
                 [43.5, 36, 28.5, 12.5, 4.0, 2.0, 4.0, 4.5, 2.0, 2.5, 2.5, 2.5, 2.0, 2.0, 1.5]],
    "da_lpft": [None,
                [50.5, 50.5, 48.0, 33.5, 14.0, 9.5, 7.0, 3.5, 2.5, 2.5, 1.5, 2.5, 1.0, 1.0, 1.0],
                [56, 56, 55.5, 33, 13.5, 3.0, 1.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0],
                [46, 46, 45.5, 26, 16, 11.5, 6.0, 3.5, 3.0, 2.0, 3.0, 2.5, 2.0, 1.0, 1.5]],
}
ZERO_SHOT = [3.0, 2.0, 0.5, 2.0]
GOOD = {"scratch": [[2304000, 4608000, 4608000], [4608000, 3072000, 2304000], [153600, 153600, 460800],
                    [3072000, 3072000, 4608000]],
        "te_lpft": [[153600] * 3] * 4}
P_CLEARED = [(0.04, 0.95), (0.03, 0.87), (0.00, 0.89), (0.02, 0.93), (0.03, 0.97), (0.04, 0.91), (0.02, 0.95),
             (0.03, 0.93), (0.07, 0.96), (0.05, 0.88), (0.01, 0.94), (0.02, 0.96)]
P_IDEAL = [(0.00, 1.00), (0.04, 0.83), (0.02, 0.88), (0.01, 0.96)]
P_TIME = [(0.00, 0.98), (0.01, 0.95), (0.00, 0.97), (0.00, 0.96)]
P_NOBREAK = (0.98, 0.01)
C_TE, C_DA, C_SC, C_TEP, GATE = "#0072B2", "#E69F00", "#4D4D4D", "#7FB8DA", "#DDEFE3"


def main(out: Path):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out"})
    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.08], hspace=0.62, wspace=0.14, left=0.105, right=0.97, top=0.80,
                          bottom=0.085)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    for i, ax in enumerate(axs):
        ax.set_xscale("symlog", linthresh=7680, linscale=0.5)
        ax.set_yscale("symlog", linthresh=3, linscale=1.2)
        ax.set_xlim(-6000, 1.1e7)
        ax.set_ylim(-1.2, 140)
        ax.axhspan(-1.2, 3, color=GATE, zorder=0, lw=0)
        ax.plot(OUT, CURVES["scratch"][i], color=C_SC, lw=1.2, zorder=3)
        if CURVES["da_lpft"][i] is not None:
            ax.plot(OUT, CURVES["da_lpft"][i], color=C_DA, lw=1.2, ls=(0, (4, 2)), zorder=3)
        ax.plot(OUT, CURVES["te_plain"][i], color=C_TEP, lw=1.0, ls=(0, (1, 1.5)), zorder=3)
        ax.plot(OUT, CURVES["te_lpft"][i], color=C_TE, lw=2.0, zorder=4)
        ax.plot([0], [ZERO_SHOT[i]], marker="*", ms=10, color=C_TE, mec="white", mew=0.6, ls="none", zorder=5)
        ax.xaxis.set_major_locator(FixedLocator([0, 1e4, 1e5, 1e6]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0", "10k", "100k", "1M"]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([0, 1, 3, 10, 30, 100]))
        ax.yaxis.set_minor_locator(NullLocator())
        if i == 0:
            ax.yaxis.set_major_formatter(FixedFormatter(["0", "1", "3", "10", "30", "100"]))
            ax.set_ylabel("Worst gap to the doctor\nwho knows the break (points)")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(TITLES[i])
    axs[0].text(1.4e4, 0.0, "gate", fontsize=7, color="#2E7D4F", va="center")
    fig.text(0.5375, axs[0].get_position().y0 - 0.068, "Outcomes seen in training", ha="center", va="center", fontsize=8)
    fig.text(0.105, 0.985, "Knowing the hour first makes each decision cheap to learn", ha="left", va="top", fontsize=9)
    handles = [Line2D([], [], color=C_TE, lw=2.0, label="from the time encoder (LP-FT)"),
               Line2D([], [], color=C_TEP, lw=1.0, ls=(0, (1, 1.5)), label="from the time encoder (plain)"),
               Line2D([], [], color=C_TE, marker="*", ms=9, ls="none", mec="white", label="time encoder, zero-shot"),
               Line2D([], [], color=C_DA, lw=1.2, ls=(0, (4, 2)), label="from the decision agent (LP-FT)"),
               Line2D([], [], color=C_SC, lw=1.2, label="from scratch")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10, 0.955), ncol=3, handlelength=2.2,
               columnspacing=1.4)

    ae = fig.add_subplot(gs[1, 0:2])
    xs = np.arange(4)
    for key, col, mk, dx in [("scratch", C_SC, "o", -0.18), ("te_lpft", C_TE, "D", 0.18)]:
        for i in range(4):
            v = np.array(GOOD[key][i], float)
            ae.scatter(xs[i] + dx + np.array([-0.06, 0.0, 0.06]), v, s=18, color=col, marker=mk, zorder=3,
                       edgecolor="white", linewidth=0.4)
            ae.plot([xs[i] + dx - 0.12, xs[i] + dx + 0.12], [np.median(v)] * 2, color=col, lw=1.8, zorder=4)
    ae.set_yscale("log")
    ae.set_ylim(5e4, 2.2e7)
    ae.yaxis.set_major_locator(FixedLocator([1e5, 1e6, 1e7]))
    ae.yaxis.set_major_formatter(FixedFormatter(["100k", "1M", "10M"]))
    ae.yaxis.set_minor_locator(NullLocator())
    ae.set_xticks(xs)
    ae.set_xticklabels(["Doses\n8, 17, 21 h", "Doses\n6, 14, 22 h", "Night\nshift", "Meals"])
    ae.set_xlim(-0.55, 3.55)
    ae.set_ylabel("Outcomes until the\ngate holds for good")
    for i, r in enumerate(["30×", "20×", "1×", "20×"]):
        ae.text(xs[i], 9.0e6, r, ha="center", va="bottom", fontsize=8,
                fontweight="bold" if r != "1×" else "normal", color="#222222")
    ae.set_title("Fewer outcomes on every seed")
    ae.legend(handles=[Line2D([], [], marker="o", color=C_SC, ls="none", ms=4, label="from scratch"),
                       Line2D([], [], marker="D", color=C_TE, ls="none", ms=4, label="from the time encoder")],
              loc="lower left", handletextpad=0.3, bbox_to_anchor=(0.0, 0.28))

    af = fig.add_subplot(gs[1, 2:4])
    af.scatter(*zip(*P_CLEARED), s=22, color=C_SC, marker="o", zorder=3, edgecolor="white", linewidth=0.4,
               label="outcome-only, trained with breaks (12)")
    af.scatter(*zip(*P_TIME), s=26, color=C_TE, marker="D", zorder=4, edgecolor="white", linewidth=0.4,
               label="time encoder, zero-shot (4)")
    af.scatter(*zip(*P_IDEAL), s=30, facecolor="none", edgecolor="black", marker="s", linewidth=0.9, zorder=5,
               label="ideal doctor (4)")
    af.scatter([P_NOBREAK[0]], [P_NOBREAK[1]], s=50, color="black", marker="X", zorder=5,
               label="outcome-only, trained without breaks")
    af.set_xlim(-0.07, 1.07)
    af.set_ylim(-0.07, 1.1)
    af.set_xticks([0, 0.5, 1])
    af.set_yticks([0, 0.5, 1])
    af.set_xlabel("Follows a moved server")
    af.set_ylabel("Follows a moved sun")
    af.text(0.13, 0.92, "gate cleared:\nreads the sources", fontsize=7, color="#333333", va="center")
    af.text(0.93, 0.17, "gate never cleared:\nvotes with the clocks", fontsize=7, color="#333333", ha="right", va="center")
    af.set_title("Trained with breaks, they act like the ideal")
    af.legend(loc="center", handletextpad=0.3, bbox_to_anchor=(0.55, 0.5))

    for ax, letter in zip(axs + [ae, af], "abcdef"):
        ax.text(-0.13 if ax in (ae, af) else -0.18, 1.04, letter, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1] / "docs" / "time_of_day_experiment_d.png")
