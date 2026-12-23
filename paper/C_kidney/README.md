# Appendix C: kidney function

**Question.** Creatinine rises. Did the kidney get worse, or did the diet change?

| File | What it gives |
|---|---|
| `train_agents.py` → `train_agents_seed0.json`, `train_agents_seeds12.json` | 18 simulated months, trained with and without shifts in the markers |
| `worst_gaps.json`, `sensitivity.py` → `sensitivity.json` | Figure 4A: worst excess error 2.4 points with marker shifts, 5.1 to 5.6 without |
| `ark_test.py` → `ark_test.json` | Figure 4B: 2,433 people of the ARK cohort. GFR within 30% in 74 to 76% of cases, against 70% for the combined CKD-EPI equation |
| `single_visit.py` | what one visit can and cannot show |
| `predictions_written_before_the_test.md` | what I expected before opening the cohort |

The cohort's records are not in this repository. `ark_test.py` says where to get them.
