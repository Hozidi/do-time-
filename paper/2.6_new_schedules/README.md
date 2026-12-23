# Section 2.6: one representation of time, four schedules

**Paired test.** Take 5,000 records. In one copy only the server moves three hours. In the other, everything does. A pair counts only if both decisions are right.

| Schedule | Pairs | Six models, shared faults | Independent faults | Present round only |
|---|---:|---:|---:|---:|
| Original doses | 2,157 | 94.3 to 97.8% | 1.1% | 94.4% |
| Revised doses | 916 | 92.1 to 96.1% | 3.6% | 90.4% |
| Night shift | 1,314 | 98.9 to 99.6% | 6.4% | 96.3% |
| Meals | 2,561 | 95.4 to 97.5% | 2.5% | 95.7% |

| File | What it gives |
|---|---|
| `paired_test.py` → `paired_test_counts.csv` | the table above, at interval starts and at midpoints |
| `labels_to_success.json` | Figure 6: decision labels used by each run until it kept passing |
| `label_efficiency.json` | the training curves behind the control encoders |

```sh
python paper/2.6_new_schedules/paired_test.py                  # 10 seconds; needs checkpoints/any_source_can_shift
```

The present round is often enough here, so this test alone does not show that a model learned how the ward evolves.
