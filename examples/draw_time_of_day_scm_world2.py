"""
Draws docs/time_of_day_scm_world2.png, world 2 of the Richens & Everitt experiment (causal_worlds/time_of_day_world.py,
set_world(2)): the same three hidden sources as world 1, with two changes that give every training intervention its
own mark on what the agent reads:
  - a time server is wrong by a whole number of hours (a time-zone or daylight-saving error), so the minutes stay right;
  - a record holds the last 12 hours of rounds (12, 9, 6, 3, 2 and 1 hours ago, and now), so it reaches daylight.
  (a) the world; (b) the mark each training intervention leaves on a record; (c) the regret no single policy can avoid
      (robust ideal against the doctor who knows the intervention, 500 records per intervention, from
      examples/tod_attainability.py), world 1 against world 2.

    python examples/draw_time_of_day_scm_world2.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_time_of_day_scm import ALARM, blank, letter, world  # noqa: E402  (same nodes, colours and style)

OUT = Path(__file__).resolve().parents[1] / "docs" / "time_of_day_scm_world2.png"
KINDS = ["no intervention", "window sensor blocked", "one device clock random", "one device clock drifting",
         "server shifted", "patient jet-lagged"]
# examples/tod_attainability.py --world 1 --n 500 and --world 2 --n 500 (seed 4242), 12-13 Dec 2026
REGRET = {"world 1": [0.0, -0.2, 0.0, 0.4, 15.6, 1.8], "world 2": [0.0, 0.0, 0.0, 0.6, 0.8, 0.0]}
VOTE_SERVER = {"world 1": 43.6, "world 2": 41.0}
MARKS = [("one clock drifting\nor random", "that clock alone disagrees\nwith the other three"),
         ("server off by k\nwhole hours", "the four clocks agree with each\nother, but sit exactly k hours off\n"
                                          "the sun in the daylight rounds"),
         ("window sensor\nblocked", "sensor 1 stays near 0 in rounds\nthat clocks and body put in daylight"),
         ("patient\njet-lagged", "the body is off from both\nthe sun and the clocks")]


def draw():
    fig = plt.figure(figsize=(7.2, 9.6))
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.5, 0.42, 0.62], hspace=0.2)

    ax = fig.add_subplot(gs[0])
    blank(ax, (-0.3, 11.2), (-1.45, 8.3))
    world(ax, 8, hl=("server", "pump", "window", "bodyclock"))
    ax.text(-0.3, 8.25, "Training interventions (robust agent)\n  one clock drifting or random\n"
            "  the server off by 1 to 6 whole hours\n  the window sensor blocked\n  the patient jet-lagged",
            fontsize=7, color=ALARM, ha="left", va="top", linespacing=1.3)
    ax.text(11.2, 8.25, "Each record: 7 rounds,\n12, 9, 6, 3, 2 and 1 hours\nago, and now", fontsize=7, ha="right",
            va="top", linespacing=1.3)
    ax.text(11.2, 1.25, "scored on\nthe true time,\nnever shown\nto the agent", fontsize=7, color="0.3", ha="right",
            va="center")
    ax.text(-0.3, -1.3, "dashed: hidden from the agent    solid: read by the agent    in brackets: the anonymous name",
            fontsize=7, color="0.3", ha="left", va="center")
    ax.set_title("World 2: the same three sources; every intervention leaves its own mark on the record", loc="left")
    letter(ax, "a")

    bx = fig.add_subplot(gs[1])
    blank(bx, (0, 10), (0, 10))
    for k, (what, mark) in enumerate(MARKS):
        x0, y0 = (0.0 if k % 2 == 0 else 5.2), (9.8 if k < 2 else 3.7)
        bx.text(x0, y0, what.replace("\n", " "), fontsize=7, color=ALARM, ha="left", va="top")
        bx.text(x0, y0 - 1.25, mark, fontsize=7, ha="left", va="top", linespacing=1.15)
    bx.set_title("The mark each training intervention leaves on a record", loc="left", fontsize=8)
    letter(bx, "b")

    cx = fig.add_subplot(gs[2])
    ys = list(range(len(KINDS)))[::-1]
    cx.axvline(0, color="0.8", lw=0.6, zorder=0)
    cx.scatter(REGRET["world 1"], ys, s=30, facecolors="white", edgecolors="0.35", lw=1.0, marker="o", zorder=3,
               label="world 1: 3-hour record, offsets of any size")
    cx.scatter(REGRET["world 2"], ys, s=26, color="#0072B2", marker="s", zorder=4,
               label="world 2: 12-hour record, whole-hour server offsets")
    cx.set_yticks(ys)
    cx.set_yticklabels(KINDS, fontsize=7)
    cx.set_xlim(-1.5, 18)
    cx.set_ylim(-0.6, len(KINDS) - 0.4)
    cx.set_xlabel("regret no single policy can avoid (points, against the doctor who knows the intervention)",
                  fontsize=7)
    cx.tick_params(axis="x", labelsize=7)
    for side in ("top", "right"):
        cx.spines[side].set_visible(False)
    cx.legend(loc="upper right", fontsize=7, frameon=False, handletextpad=0.3, borderaxespad=0.0)
    cx.set_title("Can low regret be reached at all? Best single policy, 500 records per intervention", loc="left",
                 fontsize=8)
    letter(cx, "c")
    fig.canvas.draw()
    return fig


if __name__ == "__main__":
    f = draw()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT)
    print("wrote", OUT)
