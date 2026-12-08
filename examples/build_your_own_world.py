"""Build a world with SCMStudio, draw it, check the gate; then a random pilot-style world and a nonlinear one."""
import math

import matplotlib
matplotlib.use("Agg")

from causal_worlds import Constant, Linear, Rollout, gate_table, reference_policies
from causal_worlds.studio import SCMStudio, draw_world, random_world

st = SCMStudio(["W", "F", "C", "T"], name="my_world")
st.add_arrows([("W", "F"), ("W", "T"), ("C", "T")])
st.set_roles(actions=["C"], target="T")
st.add_tier("full", ["W", "F", "C", "T"]).add_tier("partial", ["F", "C", "T"]).add_tier("minimal", ["C", "T"])
st.set_exogenous("W", sd=0.8, dwell=math.inf)
st.set_exogenous("F", sd=0.2, dwell=1)
st.set_mechanism("F", "linear", weights={"W": 1.5})
st.set_mechanism("T", "linear", weights={"W": 2.0, "C": -1.0})
st.add_shift("fan_stuck", {"F": Constant(4.0)})
st.add_shift("flipped", {"F": Linear({"W": -1.5}, {"U_F": 1.0})})
world = st.build()
print(world.summary())
draw_world(world, tier="partial").figure.savefig("my_world.png", dpi=150, bbox_inches="tight", facecolor="white")

for tier in world.tiers:
    pols = reference_policies(world)
    for name in ("pi*_O (Bayes filter over Sigma)", world.base_policy_label):
        g = gate_table(world, pols[name], tier=tier, n=200, seed=0)
        print(f"tier {tier:8s} {name:36s} certified={g['certified']}")

rw = random_world(num_nodes=8, max_fan_in=2, n_hidden=2, seed=3)
print("\n" + rw.summary())
print("random world, pi*_O certified:",
      gate_table(rw, reference_policies(rw)["pi*_O (Bayes filter over Sigma)"], "partial", 100, 0)["certified"])

nl = random_world(num_nodes=6, mechanism="poly", seed=2)
r = Rollout(nl, "partial", "none", 3, 0)
r.step([0, 0, 0])
print("\nnonlinear world simulates; exact pi*_O available:", nl.is_linear_gaussian())
