# A Brief History of do(Time)

**Learning Time as a Latent Cause.** Hocine Zidi. Research task 4 for the van der Schaar Lab, University of Cambridge, December 2026.

> Can a model distinguish the passage of time from changes in the mechanisms through which time is observed?

In a simulated hospital ward, I train a transformer (WardPFN) to infer the true hour from clocks, daylight and physiology that can fail, sometimes together. This repository holds the ward, the model, and one folder of results for each section of the paper.

## What the paper finds

| Section | Result | Folder |
|---|---|---|
| 2.1 to 2.3 | When delays beat timestamps, when one policy can be optimal under every fault, and how many independent mechanisms that takes | [2.1-2.3_theory](paper/2.1-2.3_theory) |
| 2.4, 2.5 | With the server three hours fast, dosing error is 2.2% for WardPFN and 38.6% for the same model trained without faults | [2.4-2.5_clock_failures](paper/2.4-2.5_clock_failures) |
| 2.5 | Swapping six directions of the hidden state for another patient's makes the decision follow that patient in 90% of cases, with every reading held fixed | [2.5_time_inside_the_model](paper/2.5_time_inside_the_model) |
| 2.6 | The same frozen models get both decisions right in 92.1 to 99.6% of pairs across four schedules. Pretraining on time cuts decision labels 20- to 30-fold on three of four tasks | [2.6_new_schedules](paper/2.6_new_schedules) |
| 2.7 | In a small clock world the causal network was read back from two agents, and neither handled any of 31 new interventions | [2.7_network_recovery](paper/2.7_network_recovery), [2.7_combining_hidden_states](paper/2.7_combining_hidden_states) |
| 3 | Timeductor, a pilot on elapsed time | [3_timeductor](paper/3_timeductor) |
| Appendix C | Kidney function: telling biological change from a change in its measurement | [C_kidney](paper/C_kidney) |
| Appendices D, E | What decisions can reveal about the ward's network. No recovery is claimed for the ward | [D_identifiability](paper/D_identifiability), [E_ward_recovery](paper/E_ward_recovery) |

## Check it

```sh
python check_numbers.py                               # the paper's main numbers from the saved results: plain Python, one second
pip install -e ".[dev]"
python paper/2.1-2.3_theory/check_maths.py            # the equations, numerically
python paper/2.6_new_schedules/paired_test.py         # the test of Section 2.6 on eight trained models: laptop, 10 seconds
python -m pytest -q tests                             # the simulator and the model: half a minute
```

`paired_test.py` needs the trained models, which are too large for GitHub. The link is in [checkpoints](checkpoints).

## Read the code in this order

1. [`causal_worlds/time_of_day_world.py`](causal_worlds/time_of_day_world.py) is the ward: the hidden hour, the seven readings and the faults (Figure 1).
2. [`causal_worlds/interventions.py`](causal_worlds/interventions.py) moves the clocks, or moves time itself. This is the paper's central contrast, in 60 lines.
3. [`causal_worlds/time_of_day_pfn.py`](causal_worlds/time_of_day_pfn.py) is WardPFN: `features`, `build_model`, `train_pfn`, then `p_task`, which turns its distribution over the hour into any schedule's decision.
4. [`causal_worlds/world3.py`](causal_worlds/world3.py) is the harder ward, where the server, the daylight or the body clock can each be the one that is wrong.
5. [`paper/2.6_new_schedules/paired_test.py`](paper/2.6_new_schedules/paired_test.py) puts 1 to 4 together in 70 lines.
6. [`paper/2.7_network_recovery/decoder.py`](paper/2.7_network_recovery/decoder.py) reads a causal network back from yes/no decisions (Richens and Everitt, 2024).

| In the code | In the paper |
|---|---|
| `T`, `server_shift`, `sun_shift`, `jet_lag` | true time *T*, server offset *A*, daylight shift *s*, body shift *j* |
| `set_world(2)` | the main ward: daylight is always on time (Sections 2.4 to 2.6) |
| `set_world(3)` | at most one source is wrong, and it can be any of the three (Section 2.5, Appendices D and E) |
| `robust`, `clean` | trained with faults, trained without them |
| `break`, `regime` | a fault, and the condition of a ward |
| `gate` | the three-point criterion |
| `reader told the break` | the oracle that knows the intervention |

[`training`](training) holds the four Modal scripts that trained the ward models. You only need them to train the models again.

## On the title

A Brief History of do(Time) carries four layers of meaning:

- A Brief History — the causal sequence pillar: reconstructing chronology from event order and causal delays when clocks are noisy or absent.
- $\mathrm{do}(\mathrm{Time})$ — the interventional pillar: treating observation time as a latent cause in a structural causal model and distinguishing $p(x \mid \mathrm{do}(\cdot))$ from observational fit $p(x)$.
- A nod to DAMTP — Stephen Hawking's *A Brief History of Time*, written at Cambridge's Department of Applied Mathematics and Theoretical Physics.
- "Doin' Time" — a quiet nod to Sublime / Lana Del Rey, and to the stakes of being trapped by a broken clock in a clinical setting.

---

**Use of AI tools.** The ideas, experimental design and interpretation are my own. AI tools helped edit the prose, work through and check proof steps, and write the code from my designs. I verified every proof and result.

I used Modal's free compute credits for the experiments.

[MIT licence](LICENSE)
