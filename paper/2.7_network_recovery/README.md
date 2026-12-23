# Section 2.7: reading the causal network back from decisions

**A small world.** Six time intervals, two noisy displays, faults that push a display one step. A small WardPFN and an adapted Qwen2.5-14B learn yes/no questions about the hour. Then:

1. **Recover.** Using only their yes/no decisions, read back the arrows, the prior over time and both display tables. Both agents pass every tolerance.
2. **Transfer.** Only then try 31 new settings: four combinations of familiar faults and 27 with unseen sizes. Both agents pass none.
3. **Supply the rule.** Told that pulses repeat and that the displays act independently, a calculation using the agents' own answers passes all 31.

Read `simulator.py` (the world), `decoder.py` (the recovery), `gate.py` (the tolerances), then `transfer.py` (the 31 settings). `agents.py` holds both models. `PLAN.md` and `SOURCE.sha256` were fixed before the run, so these files are kept exactly as they ran.

```sh
cd paper/2.7_network_recovery
python check_results.py ../../checkpoints/two_clocks           # rechecks every saved result
python replay.py ../../checkpoints/two_clocks                  # runs both trained models again: seconds on a laptop
```

`scores.csv` has one row per agent and setting. `launch.py` trained both agents on Modal. The full write-up is in `REPORT.md`.
