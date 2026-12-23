# Section 3: Timeductor, a pilot on elapsed time

**Question.** Does a device change while it waits, or when somebody reads it? Reading it every tick can never tell. One extra interval can.

With readings one and two ticks apart, the two effects separate: *F* = *K*₂*K*₁⁻¹ and *R* = *F*⁻¹*K*₁. On 48 simulated devices, a recurrent model given this structure and the direct matrix solution both pass all 1,152 tests with longer gaps.

Read `device.py` (the simulated devices), `learn.py` (the recurrent model), then `score.py` (the test). `summary.csv` has the scores and `REPORT.md` the full write-up.

```sh
python paper/3_timeductor/score.py                             # laptop, no checkpoints needed
```
