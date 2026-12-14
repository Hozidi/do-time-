"""
Draws docs/patient_world_scms.png: (a) the world model of time, i.e. the patient SCM as coded in
causal_worlds/patient_time_world.py (tier "partial"; the bedside monitor is left out because no tested agent saw it),
(b) the clock-only model that the clock agent and the "trust the triage date" rule act as if they hold, and
(c) the six test hospitals, each with the one mechanism its shift replaces marked in vermilion.

    python examples/draw_patient_scms.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT = Path(__file__).resolve().parents[1] / "docs" / "patient_world_scms.png"
ALARM, HID = "#D55E00", "0.45"   # vermilion = the changed mechanism; grey dashed = hidden from the doctor
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titleweight": "normal", "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def node(ax, x, y, text, kind="obs", fs=8, hl=False, ghost=False):
    style = "square,pad=0.35" if kind == "act" else "round,pad=0.35"
    ec = "none" if ghost else (ALARM if hl else (HID if kind == "hid" else "black"))
    col = ALARM if ghost else ("0.25" if kind == "hid" else "black")
    return ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3, color=col,
                   bbox=dict(boxstyle=style, fc="white", ec=ec, lw=(1.4 if hl else 0.9),
                             ls=("--" if kind == "hid" and not hl else "-")))


def edge(ax, a, b, color="black", rad=0.0, lw=0.9, label=None, lpos=0.5, loff=(0, 0), fs=7, ha="center"):
    ax.annotate("", xy=b.get_position(), xytext=a.get_position(), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8, shrinkA=1, shrinkB=1,
                                patchA=a.get_bbox_patch(), patchB=b.get_bbox_patch(),
                                connectionstyle=f"arc3,rad={rad}"))
    if label:
        (xa, ya), (xb, yb) = a.get_position(), b.get_position()
        ax.text(xa + lpos * (xb - xa) + loff[0], ya + lpos * (yb - ya) + loff[1], label, fontsize=fs, color=color,
                ha=ha, va="center", zorder=5)


def blank(ax, xl, yl):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_axis_off()


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


fig = plt.figure(figsize=(7.2, 6.5))
gs = GridSpec(3, 3, figure=fig, height_ratios=[1.55, 1, 1], hspace=0.62, wspace=0.12)

# a: world model of time
ax = fig.add_subplot(gs[0, :2])
blank(ax, (0, 10), (0, 6.4))
inc = node(ax, 3.0, 5.85, "incubation", "hid")
tpk = node(ax, 7.0, 5.85, "time to peak", "hid")
inf = node(ax, 1.0, 4.4, "infection", "hid")
ons = node(ax, 5.0, 4.4, "onset", "hid")
pk = node(ax, 9.0, 4.4, "peak", "hid")
rex = node(ax, 1.0, 2.6, "exposure record")
ron = node(ax, 4.0, 2.6, "triage onset date")
rpk = node(ax, 9.0, 2.6, "peak timestamp")
dose = node(ax, 2.6, 0.7, "dose time", "act")
resp = node(ax, 6.8, 0.7, "response")
for a_, b_ in [(inf, ons), (inc, ons), (ons, pk), (tpk, pk), (inf, rex), (pk, rpk), (dose, resp), (ons, ron)]:
    edge(ax, a_, b_)
edge(ax, ons, resp, rad=-0.15)
ax.text(0.0, -0.35, "dashed: hidden from the doctor    solid: in the hospital record    square: the doctor's choice",
        fontsize=7, color="0.3", ha="left", va="center")
ax.set_title("World model of time: hidden times drive every record", loc="left")
letter(ax, "a", -0.04)

# b: clock-only model
bx = fig.add_subplot(gs[0, 2])
blank(bx, (0, 10), (0, 6.4))
ron_b = node(bx, 5.0, 4.4, "triage onset date")
dose_b = node(bx, 2.2, 0.7, "dose time", "act")
resp_b = node(bx, 7.6, 0.7, "response")
edge(bx, ron_b, resp_b, rad=-0.1, label="taken as onset", lpos=0.62, loff=(1.25, 0.25))
edge(bx, dose_b, resp_b)
bx.set_title("Clock-only model: the record is the time", loc="left")
letter(bx, "b", -0.1)

# c: six test hospitals (the time agent trained on the first three; the clock agent on "Normal" only)
conds = [("Normal", "trained", None), ("Triage clock broken", "trained", "broken"),
         ("Longer incubation", "trained", "incub"), ("Logged 2 days late", "held out", "late"),
         ("Peak entered as onset", "held out", "peak"), ("God shifts all of time", "held out", "god")]
for k, (name, status, kind) in enumerate(conds):
    cx = fig.add_subplot(gs[1 + k // 3, k % 3])
    blank(cx, (0, 10), (0, 4.2))
    i_ = node(cx, 1.2, 3.0, "infection", "hid", fs=7, hl=(kind == "god"))
    o_ = node(cx, 5.0, 3.0, "onset", "hid", fs=7)
    p_ = node(cx, 8.8, 3.0, "peak", "hid", fs=7)
    t_ = node(cx, 5.0, 0.7, "triage date", fs=7)
    edge(cx, i_, o_, color=(ALARM if kind == "incub" else "black"), lw=(1.4 if kind == "incub" else 0.9),
         label=("5 days, not 3" if kind == "incub" else None), loff=(0, 0.6))
    edge(cx, o_, p_)
    if kind == "broken":
        edge(cx, node(cx, 1.4, 1.75, "random date", fs=7, ghost=True), t_, color=ALARM, lw=1.4)
    elif kind == "peak":
        edge(cx, p_, t_, color=ALARM, lw=1.4)
    else:
        edge(cx, o_, t_, color=(ALARM if kind == "late" else "black"), lw=(1.4 if kind == "late" else 0.9),
             label=("+2 days" if kind == "late" else None), loff=(0.45, 0), ha="left")
    if kind == "god":
        cx.text(1.2, 1.5, "+2 days,\nevery event moves", fontsize=7, color=ALARM, ha="center", va="center")
    cx.set_title(name, loc="left", fontsize=8)
    cx.set_title(status, loc="right", fontsize=7, color=("0.3" if status == "trained" else ALARM),
                 fontweight=("normal" if status == "trained" else "bold"))
    if k == 0:
        c_ax = cx
pos = c_ax.get_position()
fig.text(pos.x0, pos.y1 + 0.045, "Test hospitals: one mechanism changed in each (vermilion)", fontsize=9,
         ha="left", va="bottom")
fig.text(pos.x0 - 0.035, pos.y1 + 0.045, "c", fontsize=10, fontweight="bold", ha="left", va="bottom")
fig.canvas.draw()   # place the node boxes before the arrows are clipped to them
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT)
