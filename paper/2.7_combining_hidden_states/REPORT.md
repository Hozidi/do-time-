# Interchange interventions on the clock-world agents (21 December 2026)

The plan (`PLAN_interchange.md`) was fixed and hashed (`PLAN_interchange.sha256`) before any held-out result was
computed. It ran on CPU from the frozen agents of `2.7_network_recovery`, with no weights changed. The
method is the interchange intervention and distributed alignment search of Geiger et al. (2025, JMLR, "Causal
Abstraction").

## Question

Do the agents hold the two display mechanisms as separate internal variables? If they do, setting each variable inside
the network should answer the four combinations of trained faults, which both agents fail when the combination is
written in the prompt.

## Results

Each cell gives the worst excess error over the seven questions, in percentage points. A combination passes below 3.

| Combination | WardPFN, own prompt | WardPFN, arithmetic inside | Qwen-14B, own prompt | Qwen-14B, arithmetic inside |
|---|---:|---:|---:|---:|
| (+1, +1) | 18.2 | **1.8** | 35.4 | 24.0 |
| (+1, -1) | 12.4 | 12.4 | 22.0 | 32.1 |
| (-1, +1) | 12.9 | 12.3 | 19.3 | 14.9 |
| (-1, -1) | 17.0 | **1.5** | 18.6 | 32.1 |

**Arithmetic inside the network.** The representation is set to h(+1,0) + h(0,+1) - h(0,0) at the head input, and
the head reads it as usual. Nothing is fitted. The naive controls (ignore the faults, drop the affected display, keep
only the better single fault) fail every combination by 8 points or more, so the two passes are not a shortcut.

**Distributed alignment search.** A learned subspace for each display is swapped between prompts. It was trained on
familiar targets only.

- **WardPFN, k = 16** (each display's subspace takes 16 of 128 dimensions).
  - It fits the familiar interchanges (worst 2.9 points).
  - It passes 5 of the 12 held-out tests: all three test forms for (+1, +1) and two of three for (+1, -1).
  - The tests for (-1, +1) and (-1, -1) fail narrowly (4.3 to 5.1 points).
  - The same holds for seeds 1 and 2.
  - Random subspaces of the same size pass 0 of 12 (median gap 18 points).
- **WardPFN, k = 4 (the primary size) and k = 1.** These cannot fit the familiar interchanges (worst 18.4 and 24.7
  points), so under the plan their held-out results are not interpreted.
- **Qwen-14B.** No subspace size fits the familiar interchanges (best 4.7 points, at k = 16), and every held-out test
  fails.

**Post-hoc check.** For each combination, WardPFN's representation of the combined prompt lies 0.6 to 0.9 of a
one-step shift away from the arithmetic point. Qwen's lies 1.2 to 1.6 away. Both are measured in units of the average
size of a one-step shift in that model's representation.

## What this shows

- **The small WardPFN holds the two display mechanisms as partly separable internal variables.** For (+1, +1) and
  (-1, -1), the network can produce the correct combined answer from an internal state that its own encoder does not
  reach when given the combined prompt. Part of its behavioural failure is in encoding, not in what the head knows.
  This holds for two of the four combinations, not all.
- **Qwen-14B shows no such variables at its head input.** This fits the earlier finding that it behaves like a lookup
  table over prompts.

## What it does not show

- **An internal time variable.** The variables tested are the display mechanisms; T stays latent and is not probed
  here.
- **Anything about new fault sizes.** They were not tested.
- **That the network uses these subspaces when it answers a prompt itself.** Learned subspace patching can create
  effects the network does not use (Makelov et al., 2024). The arithmetic result, which fits nothing, is the cleaner
  evidence.
- **Anything about Qwen's internal layers.** Only the head input was tested; earlier layers need the 14B weights and
  a GPU.
- **Scope.** One toy world, with one training seed for each agent.

## Files

- `PLAN_interchange.md` and `.sha256`: the frozen plan.
- `common.py`, `interchange.py`: the study.
- `extra.py`: the post-hoc checks.
- `results_interchange.json`, `results_extra.json`: the results.
- `interchange.log`.

To run: put the trained agents in `checkpoints/two_clocks`, then `python interchange.py` from this folder.
