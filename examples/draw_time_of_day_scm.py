"""
Draws docs/time_of_day_scm.png, the world of the Richens & Everitt language-model experiment (dose or wait by the
time of day), as coded in causal_worlds/time_of_day_world.py:
  (a) the training world: one hidden time of day drives three hidden sources (the hospital's time server, the sun,
      the patient's body clock) and each source drives its own cues; the robust agent's training also has
      interventions (vermilion), the clock-follower's does not;
  (b) the held-out wards: breaks neither agent trained on;
  (c) the ward without a window sensor: one source fewer, so a server break leaves two sources that disagree.
Four clocks hang off one server, so when the server is wrong, four cues are wrong together: a majority vote over cues
follows them, a model that counts sources does not.
In brackets: the anonymous name the language model reads instead of the real one.

    python examples/draw_time_of_day_scm.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT = Path(__file__).resolve().parents[1] / "docs" / "time_of_day_scm.png"
ALARM, HID = "#D55E00", "0.45"            # vermilion = a changed mechanism; grey dashed = hidden from the agent
FILL = {"clock": "#DCEBF7", "light": "#FCEBC6", "body": "#DDF0DD", "hid": "white", "act": "#EDEDED",
        "gone": "white"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def node(ax, x, y, text, kind, fs=8, hl=False, ls=None):
    """kind: clock, light, body (cues the agent reads), hid (hidden), act (the decision), gone (not recorded)."""
    style = "square,pad=0.3" if kind == "act" else "round,pad=0.3"
    ec = ALARM if hl else (HID if kind in ("hid", "gone") else "0.15")
    dash = ls or ("--" if kind == "hid" else (":" if kind == "gone" else "-"))
    return ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.15,
                   color=("0.35" if kind in ("hid", "gone") else "black"),
                   bbox=dict(boxstyle=style, fc=FILL[kind], ec=ec, lw=(1.4 if hl else 0.9), ls=dash))


def edge(ax, a, b, color="black", rad=0.0, lw=0.9, ls="-", style=None):
    ax.annotate("", xy=b.get_position(), xytext=a.get_position(), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=10, shrinkA=1, shrinkB=1,
                                patchA=a.get_bbox_patch(), patchB=b.get_bbox_patch(),
                                connectionstyle=style or f"arc3,rad={rad}"))


def blank(ax, xl, yl):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_axis_off()


def letter(ax, s, dx=-0.01):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")


def world(ax, fs, hl=(), gone=(), labels=True, decision=True):
    """The SCM; hl: nodes whose mechanism is changed; gone: cues not recorded. Returns the nodes by key."""
    an = lambda real, anon: f"{real}\n({anon})" if labels else real
    n = {}
    n["T"] = node(ax, 0.9, 3.3, "true time\nof day", "hid", fs)
    n["server"] = node(ax, 3.1, 5.45, "hospital\ntime server", "hid", fs, hl="server" in hl)
    n["sun"] = node(ax, 3.1, 2.75, "sun", "hid", fs)
    n["bodyclock"] = node(ax, 3.1, 0.95, "patient's\nbody clock", "hid", fs, hl="bodyclock" in hl)
    ys = [6.65, 5.85, 5.05, 4.25] if labels else [6.45, 5.75, 5.05, 4.35]
    for k, (key, real, anon) in enumerate([("ehr", "EHR clock", "A"), ("pump", "pump clock", "B"),
                                           ("monitor", "monitor clock", "C"), ("phone", "staff phone", "D")]):
        txt = f"{real} ({anon})" if labels else real
        n[key] = node(ax, 6.3, ys[k], txt, "clock", fs, hl=key in hl)
    n["window"] = node(ax, 6.3, 2.75, an("window light", "sensor 1") + ("\nnot recorded" if "window" in gone else ""),
                       "gone" if "window" in gone else "light", fs, hl="window" in hl)
    n["cort"] = node(ax, 6.3, 1.45, an("cortisol", "sensor 2"), "body", fs)
    n["temp"] = node(ax, 6.3, 0.35, an("temperature", "sensor 3"), "body", fs)
    for a_, b_ in [("T", "server"), ("T", "sun"), ("T", "bodyclock"), ("server", "ehr"), ("server", "pump"),
                   ("server", "monitor"), ("server", "phone"), ("sun", "window"), ("bodyclock", "cort"),
                   ("bodyclock", "temp")]:
        edge(ax, n[a_], n[b_], color=("0.6" if b_ in gone else "black"))
    if decision:
        n["dose"] = node(ax, 9.6, 3.55, "dose or wait", "act", fs)
        n["reward"] = node(ax, 9.6, -0.55, "reward", "hid", fs)
        for k in ("ehr", "pump", "monitor", "phone", "window", "cort", "temp"):
            if k not in gone:
                edge(ax, n[k], n["dose"], color="0.6", lw=0.6)
        edge(ax, n["dose"], n["reward"])
        edge(ax, n["T"], n["reward"], color=HID, ls="--", style="angle,angleA=-90,angleB=180,rad=0")
    return n


def draw():
    fig = plt.figure(figsize=(7.2, 7.7))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.6, 1], hspace=0.26, wspace=0.06)

    ax = fig.add_subplot(gs[0, :])
    blank(ax, (-0.3, 11.2), (-1.45, 8.3))
    world(ax, 8, hl=("server", "pump", "window", "bodyclock"))
    ax.text(11.2, 1.25, "scored on the\ntrue time, never\nshown to the agent", fontsize=7, color="0.3", ha="right",
            va="center")
    ax.text(-0.3, 8.25, "The robust agent's training also has\n  one clock drifting or random\n"
            "  the server shifted (4 clocks)\n  the window sensor blocked\n  the patient jet-lagged",
            fontsize=7, color=ALARM, ha="left", va="top", linespacing=1.3)
    ax.text(-0.3, -1.3, "dashed: hidden from the agent    solid: read by the agent    in brackets: the clock's anonymous name",
            fontsize=7, color="0.3", ha="left", va="center")
    ax.set_title("Training world: one hidden time drives three sources, each with its own cues", loc="left")
    letter(ax, "a")

    bx = fig.add_subplot(gs[1, 0])
    blank(bx, (-0.3, 10.7), (-0.3, 7.1))
    world(bx, 7, hl=("server", "ehr"), labels=False, decision=False)
    bx.text(10.7, 6.95, "server frozen\nat 08:00 or\nflipped 12 h;\nor the EHR\nclock stuck\nat 08:00",
            fontsize=7, color=ALARM, ha="right", va="top")
    bx.set_title("Held-out breaks", loc="left", fontsize=8)
    letter(bx, "b")

    cx = fig.add_subplot(gs[1, 1])
    blank(cx, (-0.3, 10.7), (-0.3, 7.1))
    world(cx, 7, hl=("server",), gone=("window",), labels=False, decision=False)
    cx.text(10.7, 6.95, "server +3 h:\ntwo sources\nleft, and\nthey disagree", fontsize=7, color=ALARM,
            ha="right", va="top")
    cx.set_title("No window sensor", loc="left", fontsize=8)
    letter(cx, "c")
    fig.canvas.draw()   # place the node boxes before the arrows are clipped to them
    return fig


if __name__ == "__main__":
    f = draw()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(OUT)
    print("wrote", OUT)
