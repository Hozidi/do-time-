# A Brief History of do(Time): Learning Time as a Latent Cause

Code for a short report on one capability: **telling a broken clock from a changed time**.

Time is never observed directly. A clinic reads it from clocks, daylight, the body and the order of events, and any
of these can break. We treat time as a hidden cause and every clock as one of its noisy children. A model that
understands time acts as well as one told which clock broke, and by Richens and Everitt (2024) a model that keeps
deciding well across a rich enough family of breaks must have learned an approximate causal model. Everything here
is simulated from stated mechanisms, apart from one pre-registered test on real kidney patients (ARK).

## Install

```bash
git clone https://github.com/Hozidi/do-time- && cd do-time-
pip install -e .                      # numpy, scipy, networkx, matplotlib
pip install -e ".[time]"              # + torch and pandas: the PFNs, the kidney agents and the ARK test
pip install modal && modal setup      # only for the GPU runs (costs below)
```

## One command per result

CPU unless a cost is given. GPU runs go through [Modal](https://modal.com), save a checkpoint every few minutes and
resume with `--run-id`; download their outputs with `modal volume get lcw-results <folder>`.

**Part I: latent event times (theory and the PFN heads)**

| Result | Command | Time or cost |
|---|---|---|
| Train the PFN, three seeds | `modal run --detach modal_pfn.py --seeds 0,1,2 --minutes 60` | about $1 a seed |
| Tables (crossovers, total correlations) | `python examples/analyse_pfn.py RUN_FOLDER` | seconds |
| Figure `docs/pfn_heads.png` | `python examples/draw_pfn_figure.py RUN_FOLDER` | seconds |

**Part II: the hospital clock (world 2)**

| Result | Command | Time or cost |
|---|---|---|
| Figure `docs/time_of_day_scm_world2.png` | `python examples/draw_time_of_day_scm_world2.py` | seconds |
| Attainability: can any single policy reach low regret? | `python examples/tod_attainability.py --world 2 --desync 1 --history 12,9,6,3,2,1,0 --n 500` | 30 s |
| Reference doctors for every ward | `python examples/tod_decision_references.py` | minutes |
| WardPFN, three arms, twelve test wards | `modal run --detach modal_tod_pfn.py` | 20 min, about $1 |
| Missing sensor read as blocked | `python examples/tod_missing_as_blocked.py results/state.pt` | a minute |
| Experiment D (time encoder to decisions) | `modal run --detach modal_tod_pfn.py --decisions-only --time-run RUN` | about $0.60 |
| Experiment D, LP-FT follow-up and seeds | `--followup-only` and `--seeds-only` (see `modal_tod_pfn.py`) | $0.35 and $0.75 |
| Figure `docs/time_of_day_experiment_d.png` | `python examples/draw_time_of_day_experiment_d.py` | seconds |
| Learning curves, cleared or not (trees) | `python examples/tod_learning_curve.py` | minutes |

**Part III: kidney stage as a hidden time**

| Result | Command | Time |
|---|---|---|
| One visit: calibration and attainability | `python examples/kidney_single_visit.py` | a minute |
| Over 18 months: three agents, one seed | `python examples/kidney_train_agents.py --seed 0` (then `1`, `2`) | 5 min a seed |
| Figure `docs/kidney_time.png` | `python examples/draw_kidney_time.py results` | seconds |
| Pre-registered test on ARK's real patients | `python examples/kidney_ark.py iohexol_mGFR_eGFR` | seconds |
| Sensitivity sweep | `python examples/kidney_sweep.py` | 25 min |

The ARK data are not in this repository: clone
[ARKconsortium/iohexol_mGFR_eGFR](https://github.com/ARKconsortium/iohexol_mGFR_eGFR) and pass its folder.

Saved results sit at the repository root (`results_kidney_*.json`), in `results/tables/` (ward and probe reference
tables) and in `docs/`. Predictions written before the
tests they predict: `docs/kidney_predictions.md`, `docs/tod_llm_predictions.md`, `docs/cue_transfer_predictions.md`.
Tests: `pytest`.

## What to read, in order

| Module | What it is |
|---|---|
| `causal_worlds/pfn_theory.py` | Part I in closed form: the exact Gaussian posterior, its total correlations and crossovers |
| `causal_worlds/pfn_time.py` | Part I learned: one PFN backbone with clock, delay and order-first heads |
| `causal_worlds/time_of_day_world.py` | Worlds 1 and 2: hidden time, three sources (server, sun, body), their cues and breaks; the ideal doctors and the majority vote |
| `causal_worlds/time_of_day_pfn.py` | WardPFN: reads a whole ward of records at once |
| `causal_worlds/kidney_world.py` | Part III, one visit: GFR hidden, creatinine and cystatin C as clocks, CKD-EPI, Bayes readers |
| `causal_worlds/kidney_time.py` | Part III over time: trajectories, progression calls, the sequence agents |

Earlier work in the same repository, not needed for the report: the Learning Causal Worlds pilot (`world.py`,
`simulator.py`, `filtering.py`, `rollout.py`, `studio.py`, `presets.py`, `text.py`, `llm.py`, `experiment.py`,
`recovery.py`, `cli.py`, `reference/pilot.py`, `modal_app.py`; its README is `docs/learning_causal_worlds_README.md`; the pilot on its own is public at
[Hozidi/learning-causal-worlds](https://github.com/Hozidi/learning-causal-worlds)),
the onset world (`patient_time_world.py`), the transfer of a time encoder (`time_transfer.py`, `time_cues.py`) and
language-model agents in the time-of-day world (`time_of_day_llm.py`, `time_of_day_run.py`, `modal_tod.py`).

## Licence

MIT.

---

### On the title

*A Brief History of do(Time)* carries four layers of meaning:

* **A Brief History** — the *causal sequence* pillar: reconstructing chronology from event order and causal delays when clocks are noisy or absent.
* **$\mathrm{do}(\text{Time})$** — the *interventional* pillar: treating observation time as a latent cause in a structural causal model and distinguishing $p(x \mid \mathrm{do}(\cdot))$ from observational fit $p(x)$.
* **A nod to DAMTP** — Stephen Hawking's *A Brief History of Time*, written at Cambridge's Department of Applied Mathematics and Theoretical Physics.
* **"Doin' Time"** — a quiet nod to Sublime / Lana Del Rey, and to the stakes of being trapped by a broken clock in a clinical setting.
