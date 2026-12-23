# Appendix E: trying to recover the ward's network

**No recovery is claimed here.** Five larger WardPFNs stay within three points of a reader told the intervention in all 40 training settings. The two trained on the exact posterior passed the amended recovery test. An audit then found that every reference had read each five-minute slot at its start instead of its midpoint. Scored against midpoints, both fail.

| File | What it gives |
|---|---|
| `PREREGISTRATION.md` | the criterion, and every amendment with its date |
| `score_agent.py` → `agent_*.json` | each agent against the criterion, before the correction |
| `audit_grid_and_stuck_sensor.py`, `audit_rescore_on_midpoints.py` | the audit and the corrected scores |
| `finetune_on_drawn_times.py`, `finetune_on_posteriors.py` | the fine-tuning |

In `agent_posterior_*.json`, the entries for unseen shifts of 4 to 6 hours are withdrawn (Amendment 10), because new interventions are only tested after recovery.

The pre-registration uses the file names of the time: `mix_xl_verdict.py` is now `score_agent.py`, `modal_xl.py` is `training/train_appendix_E.py`, and "the told doctor" is the reader told the intervention.
