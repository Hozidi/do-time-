# Learning Causal Worlds: simulator and certification gate

*This was the repository README before the do(Time) report; it describes the Learning Causal Worlds pilot code that is still here. Paths below are from the repository root.*

Code for the testbed behind the PhD proposal *Learning Causal Worlds: Does Matched Performance Imply a Shared Causal Representation?* (Hocine Zidi).

The project asks whether language-model agents that reach the same behavioural standard in a shared causal environment end up with the same internal representation of that environment. To compare internals fairly, every agent first has to pass a behavioural gate showing its behaviour reflects the environment's causal structure (following Richens and Everitt, 2024). This repository contains that environment and that gate:

- **`CausalWorldSimulator`**: interactive, resettable environments driven by acyclic structural causal models (SCMs), with roles A ⊆ O ⊆ V (actuators, observed nodes, all nodes) and a target Y in O \ A.
- **`SCMStudio`**: a builder for new worlds (arrows, roles, observability tiers, linear, polynomial or custom mechanisms, noise dwell times, shift families), with a DAG drawing and a random-world generator that controls graph size and parent fan-in.
- **An exact Bayes filter** for linear-Gaussian worlds, giving the observability-specific optimal policy π\*<sub>O</sub> that the gate measures regret against.
- **The regret gate**: an agent is certified if, on every shift in the family Σ, the upper 95% bound on its per-decision regret against π\*<sub>O</sub> is at most δ (δ = 0.20, fixed before training).
- **Black-box CBN recovery**: reads the target's causal mechanism (its parents, their weights and the actuator's effect) and the target's ancestors off the agent's actions alone, by intervening on the SCM and finding where the agent is indifferent between two actions, after Richens and Everitt's constructive argument. It reports the Structural Hamming Distance and parameter error against the simulator.
- **LLM agents**: an anonymised text interface with one token per action, SFT on π\*<sub>O</sub>'s actions, GRPO from the environment's reward alone, residual-stream probes and linear CKA across agents. It runs locally or on [Modal](https://modal.com).

<p align="center"><img src="pilot_world.png" width="420" alt="Pilot world: W hidden, W to F, W to T, C to T"></p>

## Install

```bash
git clone https://github.com/hozidi/learning-causal-worlds && cd learning-causal-worlds
pip install -e .              # simulator, filter, gate (numpy, networkx, matplotlib)
pip install -e ".[llm]"       # + torch, transformers, peft for training LLM agents
pip install -e ".[modal]"     # + modal, to run arms on cloud GPUs
```

## Quick start (CPU, a few seconds)

```bash
python -m causal_worlds describe                       # the pilot world: equations, shifts, tiers
python -m causal_worlds references --goal              # gate table for the reference policies
python -m causal_worlds draw --tier partial --out world.png
python -m causal_worlds recover --tier partial         # CBN recovery from each reference policy's behaviour
```

`references` scores the hand-written reference policies against the gate. It shows what the gate is built to separate: π\*<sub>O</sub> passes by construction; the Bayes-optimal agent that believes no shift exists, and the shortcut that reads the hidden cause off the proxy F, both pass when nothing is shifted and fail badly once the proxy is broken or flipped. A model-free rule acting on the last outcome fails everywhere.

```python
from causal_worlds import CausalWorldSimulator, lcw_pilot_v2

sim = CausalWorldSimulator(lcw_pilot_v2(), tier="partial")    # W is hidden
obs = sim.reset(shift="s2_proxy_flipped", seed=0)             # {'F': ..., 'C': 0.0, 'T': ...}
obs, reward, info = sim.step({"C": 1.5})                      # reward = -(T - y*)^2
```

## The pilot world (`lcw_pilot_v2`)

Same graph and equations as Section 4 of the proposal, six decisions per episode, with t = 0 a passive observation:

| node | role | mechanism |
| --- | --- | --- |
| W | hidden confounder, persistent per episode | W ~ N(μ<sub>σ</sub>, 0.8²) |
| F | proxy sensor | F = 1.5 W + N(0, 0.2²) |
| C | actuator (25-point grid on [−6, 6]) | set by the agent, do(C = a) |
| T | target | T = 2 W − C + N(0, 1.0²); reward −(T − y\*)² |

Shift family Σ: `s0_none`; `s1_proxy_decoupled` (F := c + u with c ~ N(0, 1.5²) per episode); `s2_proxy_flipped` (F := −1.5 W + u); `s3_W_mean_shift` (W ~ N(1, 0.8²)). Observability tiers: `full` (O = {W, F, C, T}), `partial` (O = {F, C, T}) and `minimal` (O = {C, T}). With `--goal`, each episode draws a setpoint y\* from {−1.5, −1, ..., 1.5}.

π\*<sub>O</sub> knows Σ but not which shift is active. It keeps the exact posterior over (shift, W) and plays C = 2 E[W | history] − y\* snapped to the grid. Regret is the exact conditional expected regret given the history and the true shift, so it carries no sampling noise from the target; standard errors are taken across episodes. Regret against the shift-known optimum (the Richens and Everitt convention) is reported alongside.

## Reproducing the GRPO vs SFT pilot

`modal_app.py` and `python -m causal_worlds train` accept the same flags as the original pilot script (`reference/pilot.py`), plus `--recipe`, `--world`, `--tier`, `--eval-only`, `--recover-cbn` and, locally, `--device` and `--out`.

```bash
# SFT arms (Qwen3-8B-Base on an H100, about 10 minutes and $0.65 per arm)
modal run modal_app.py --goal --arms full,partial,control,base
modal run modal_app.py --goal --arms partial,control --seed 1        # further seeds
modal run modal_app.py --goal --arms control_full                    # W shown, trained without shifts
modal run modal_app.py --goal --arms partial --model Qwen/Qwen3-14B-Base

# GRPO from reward alone: the recipe that certified (about 100 minutes and $7 on an H100)
modal run modal_app.py --recipe grpo_certified --arms grpo
#   which is the same as
modal run modal_app.py --goal --arms grpo --warmup 3000 --grpo-mode per_state --grpo-samples 16 \
    --grpo-contexts 16 --grpo-entropy 0.01 --grpo-reward noiseless --grpo-lr 1e-4 --grpo-decay --grpo-minutes 100

# Linear CKA across every arm of several runs (no GPU)
modal run modal_app.py --analyse-runs RUN_A,RUN_B

# Cheap end-to-end check (Qwen3-0.6B-Base on an L4)
modal run modal_app.py --smoke --arms partial,grpo

# The same on your own GPU
python -m causal_worlds train --recipe grpo_certified --arms grpo --device cuda --out runs
```

Each arm writes `result.json` (gate table, reference policies, probe R², agreement with π\*<sub>O</sub>), `probe_data.npz`, `bank.npz` (activations on a prompt bank shared by every arm, for cross-agent comparison), `train_curve.npy` and the LoRA adapter. The printed summary is the gate table:

```
Gate: certified iff every shift has upper-95% regret vs pi*_O <= 0.2
arm          certified            s0_none s1_proxy_decoupl   s2_proxy_flipped    s3_W_mean_shift
```

Pilot result (proposal, Figure 2). SFT on π\*<sub>O</sub>'s actions across shifts certifies with W hidden (three 8B seeds and one 14B run). SFT without shifts fails where the proxy breaks. GRPO from reward alone certified on seed 0 and narrowly failed on seed 1.

<p align="center"><img src="pilot_gate.png" width="820" alt="Regret against pi*_O per shift for each arm"></p>

### Arms

| arm | tier | training |
| --- | --- | --- |
| `full` | full | SFT on π\*<sub>O</sub> actions across Σ (anchor) |
| `partial` | partial | SFT on π\*<sub>O</sub> actions across Σ (certification target) |
| `control` | partial | SFT on the no-shift Bayes policy, trained on `s0_none` only |
| `control_full` | full | same, with W shown |
| `base` | partial | none (zero-shot base model) |
| `grpo` | partial | GRPO on the reward −(T − y\*)², no demonstrations |
| `grpo_full` | full | same, with W shown |

`--tier minimal` moves any arm down the observability ladder to O = {C, T}.

SFT samples behaviour from the teacher with probability 0.8 and a uniform random action otherwise, and supervises only the teacher's actions, so the model sees off-teacher histories without being trained on them. GRPO has two modes. `trajectory` replays one world for a group of sampled action sequences. `per_state` samples K actions at every decision, scores each with the environment's verifier and uses a leave-one-out baseline with one batch-wide scale, which keeps the update an unbiased estimate of the policy gradient. In the pilot world per-decision credit is exact, because the action does not change what the agent can learn about W (T + C = 2W + noise). The `--warmup` option first teaches the meaning of the action codes on prompts that say nothing about the world.

## Black-box CBN recovery

`recover_cbn(world, policy, tier)` queries the agent only through its actions. An agent minimising E[(Y − y\*)²] picks the grid action nearest a\* = (y\* − μ)/γ, where μ is the target it expects without acting and γ is the effect it expects its action to have. Where it is indifferent between two neighbouring actions, a\* sits exactly at their midpoint. So:

1. **Actuator effect γ.** Move the goal y\* with the history fixed: da\*/dy\* = 1/γ.
2. **Total effect of each node X on the target.** Apply do(X = x) for the whole episode, find the values of x where the agent's choice at its last decision switches (bisection between grid points), and fit how the indifference midpoints move: dμ/dx = −γ · da\*/dx. A non-zero total effect makes X an ancestor of the target.
3. **Direct effect.** The same, with every other non-actuator node held fixed by intervention. A non-zero direct effect makes X a parent of the target.

The output is the agent's implied target mechanism, compared with the SCM:

```
python -m causal_worlds recover --tier partial
```

| agent (pilot world, W hidden) | implied mechanism | SHD | passes the gate |
| --- | --- | --- | --- |
| π\*<sub>O</sub> | T = −1.00·C + 1.84·W | 0 | yes |
| feedback rule on the last outcome | T = −1.00·C + 2.00·W | 0 | no |
| proxy shortcut (2F/1.5) | T = −1.00·C + 1.33·F | 2 | no |
| Bayes agent that assumes no shift | T = −1.00·C + 1.24·F | 2 | no |

Truth: T = 2·W − C + noise. π\*<sub>O</sub>'s weight on W is 1.84 rather than 2 because it correctly shrinks its estimate of the hidden W towards the prior; with W shown, it recovers 2.00 exactly. The feedback rule shows why the two checks are both needed: it encodes the right mean mechanism but is too noisy to pass the gate.

To run it on a trained LLM agent, add `--recover-cbn` to a training run, or evaluate an existing adapter without retraining:

```bash
modal run modal_app.py --goal --arms grpo --resume-from RUN_ID --resume-arm grpo --eval-only --recover-cbn
python -m causal_worlds train --goal --arms partial --init-adapter runs/RUN_ID/partial/adapter --eval-only --recover-cbn
```

What it does not do: it recovers the part of the CBN that the agent's decisions depend on, meaning the target's mechanism and its ancestors. Edges that never lead to the target (W → F in the pilot) cannot be read off a target-seeking agent's behaviour; Richens and Everitt's result likewise concerns the variables upstream of the utility. Unlike in their setting, the agent is not told which intervention was made and has to infer it from the episode, so the recovered weights also reflect how well the agent infers hidden causes. Effects are linear slopes, so nonlinear worlds get a local linear summary. The recovery has been validated on the reference policies above and on random linear worlds; it has not yet been run on the trained Qwen agents.

## Building your own world

```python
import math
from causal_worlds import Linear, Constant, gate_table, reference_policies
from causal_worlds.studio import SCMStudio, random_world, draw_world

st = SCMStudio(["W", "F", "C", "T"], name="my_world")
st.add_arrows([("W", "F"), ("W", "T"), ("C", "T")])
st.set_roles(actions=["C"], target="T")
st.add_tier("full", ["W", "F", "C", "T"]).add_tier("partial", ["F", "C", "T"])
st.set_exogenous("W", sd=0.8, dwell=math.inf)          # persistent hidden cause
st.set_exogenous("F", sd=0.2, dwell=1)                 # sensor noise redrawn every step
st.set_mechanism("F", "linear", weights={"W": 1.5})
st.set_mechanism("T", "linear", weights={"W": 2.0, "C": -1.0})
st.add_shift("fan_stuck", {"F": Constant(4.0)})        # hard intervention do(F = 4)
st.add_shift("flipped", {"F": Linear({"W": -1.5}, {"U_F": 1.0})})
world = st.build()

pi_star = reference_policies(world)["pi*_O (Bayes filter over Sigma)"]
print(gate_table(world, pi_star, tier="partial", n=200, seed=0)["certified"])

world2 = random_world(num_nodes=8, max_fan_in=2, n_hidden=2, seed=3)   # pilot-style task, random DAG
```

- **Mechanisms**: `Linear`, `Polynomial`, `Custom` (a Python function or a formula such as `"np.tanh(W) + 0.5*u"`, parsed by a small whitelisted evaluator rather than `eval`) and `Constant` for hard interventions.
- **Noise dwell times**: `dwell=1` (every step), `dwell=k` (every k steps), `dwell=math.inf` (once per episode), or `dwell=(mean, sd)` for random dwell times as in the first notebook.
- **Shifts** replace mechanisms and leave the exogenous terms alone, so do(V = c), soft interventions on f<sub>i</sub> and shifts of a root's distribution are all written the same way.
- **Training on a custom world**: put a function returning the `World` in a file and pass `--world path/to/file.py:make_world`.
- **Exactness**: π\*<sub>O</sub> and the gate are exact whenever all mechanisms are linear and all dwell schedules are deterministic. The filter handles point-mass observations, such as a sensor clamped by do(F = c), correctly. Nonlinear worlds and random dwell times simulate, but `a_star()` raises `NotImplementedError`.

Presets: `lcw_pilot_v2` (the pilot), `hvac_notebook` (the first Colab world, with weather redrawn after a random dwell of about five steps and hard interventions on the fan) and `hvac_periodic` (the same with a fixed five-step dwell, which keeps the exact filter).

## Relation to `reference/pilot.py`

`reference/pilot.py` is the unmodified script that produced the proposal's figures. The package generalises it from one hard-coded world to any SCM, and the tests check that nothing changed on the pilot world:

- rollouts, π\*<sub>O</sub> and reference actions, regrets, gate tables, SFT data, warm-up data and the prompt bank match exactly (regrets to 1e-12);
- on a tiny random Qwen2-architecture model on CPU, the package's `run_arm` and the pilot's `run_arm` write the same `result.json`, bank logits and activations for SFT and for both GRPO modes, including the certified recipe.

One thing is not bit-reproducible in either version: `--grpo-decay` sets the learning rate from elapsed wall-clock time, as in the pilot runs. Add `--grpo-decay-by iters` for a reproducible schedule.

## What the gate does and does not establish

- It is a finite-shift, behavioural criterion: low regret against π\*<sub>O</sub> on every shift in Σ. It is motivated by Richens and Everitt (2024), who show that agents with bounded regret across a rich family of distributional shifts implicitly encode an approximate causal model, but it is not an instance of their theorem, and their result sets no threshold, which is why δ was fixed before training.
- Regret against π\*<sub>O</sub> can be negative. An agent that assumes no shift exists beats π\*<sub>O</sub> slightly when that assumption is true, because π\*<sub>O</sub> hedges across Σ. The gate only bounds regret from above.
- The CBN recovery reads the target's mechanism and ancestors from behaviour; it does not recover edges that never lead to the target, and it has not yet been run on the trained LLM agents. Particle filters for nonlinear worlds are not implemented yet.
- π\*<sub>O</sub> is implemented for a single actuator.

## Tests

```bash
pip install -e ".[dev]"
pytest -q          # 34 tests; the LLM tests run when torch, transformers and peft are installed
```

## Layout

| path | contents |
| --- | --- |
| `causal_worlds/world.py` | `World`, `Exogenous`, mechanisms, validation, reduced form |
| `causal_worlds/simulator.py` | `EnvBatch` (parallel episodes, common random numbers), `CausalWorldSimulator` |
| `causal_worlds/filtering.py` | exact Bayes filter over (shift, exogenous state) |
| `causal_worlds/rollout.py` | closed-loop rollouts, reference policies, regret, gate |
| `causal_worlds/text.py` | prompts, SFT data, format warm-up, shared prompt bank |
| `causal_worlds/llm.py` | SFT, GRPO (trajectory and per-state), LLM policy, ridge probes |
| `causal_worlds/experiment.py` | arms, options, recipes, `run_arm`, CKA, summary table |
| `causal_worlds/recovery.py` | black-box CBN recovery by indifference probing |
| `causal_worlds/studio.py` | `SCMStudio`, `random_world`, `draw_world` |
| `causal_worlds/presets.py` | ready-made worlds |
| `modal_app.py` | Modal runner |
| `reference/pilot.py` | original pilot script, kept for comparison |
| `examples/` | short scripts |

## References

Richens, J., and Everitt, T. (2024). Robust Agents Learn Causal World Models. ICLR 2024.

Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). arXiv:2402.03300.

Kornblith, S., et al. (2019). Similarity of Neural Network Representations Revisited (linear CKA). ICML 2019.

## Licence

MIT. See `LICENSE`.
