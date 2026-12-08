"""Simulate the pilot world, then score the reference policies against the regret gate (CPU, seconds)."""
from causal_worlds import CausalWorldSimulator, gate_table, lcw_pilot_v2, reference_policies

world = lcw_pilot_v2()
print(world.summary(), "\n")

sim = CausalWorldSimulator(world, tier="partial")          # W hidden
obs = sim.reset(shift="s2_proxy_flipped", seed=0)
print("t=0", obs)
for t in range(1, 4):
    guess = 2 * obs["F"] / 1.5                            # the proxy shortcut: wrong sign under this shift
    obs, reward, info = sim.step({"C": guess})
    print(f"t={t} C={guess:+.2f} -> T={obs['T']:+.2f} reward={reward:.2f} (true W={info['full_state']['W']:+.2f})")

print("\nGate (upper 95% regret vs pi*_O per shift; certified iff all <= 0.20):")
for name, policy in reference_policies(world).items():
    g = gate_table(world, policy, tier="partial", n=200, seed=12345, goal=True)
    print(f"  {name:36s} {'CERTIFIED' if g['certified'] else 'not certified':14s}",
          "  ".join(f"{s}: {r['vs_piO']['ub95']:.2f}" for s, r in g["shifts"].items()))
