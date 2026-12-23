# Sections 2.4 and 2.5: learning across clock failures

**Question.** If four clocks agree because they share one broken server, does the model still believe them?

| File | What it gives |
|---|---|
| `ward_checks.py` → `ward_checks.json` | WardPFN in every test ward (Table 1), the bounds nobody can beat (Table 2), error with 1, 5 and 25 records, mixed wards, which cues it follows (Figure 5) |
| `table1_midpoint_scores.log` | errors per 500 records for WardPFN, Single, Clean and Vote. Each bracket holds [scored at interval start, scored at midpoint] |
| `any_source_training.json` | Figure 2 and the harder pair, for the eight models trained where any source can shift |
| `any_source_checks.py` → `any_source_checks.json` | the main WardPFN in that ward (41.8% error with daylight three hours late), and the ideal readers |

```sh
python paper/2.4-2.5_clock_failures/ward_checks.py             # minutes on a laptop; needs checkpoints/ward
python paper/2.4-2.5_clock_failures/any_source_checks.py
```

In the harder pair, scenario A is "the server is fast, dose now", scenario B is "daylight is late, wait", and the score is the share of pairs with both right.
