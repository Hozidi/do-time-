# Section 2.5 and Appendix E: does the model use its estimate of time?

**Test.** Take the hidden state of one patient, replace its six time directions with another patient's, and leave every reading untouched. If the model uses those directions, the decision should follow the other patient. It does, in 89.5% of 1,661 cases, against 5.7% for a scrambled edit of the same size.

| File | What it gives |
|---|---|
| `ward.py` | reads the hour from the hidden state (error 9.1 to 11.8 minutes) and swaps two directions, which barely moves the model |
| `followup.py` | finds the six time directions |
| `confirm.py` | swaps the six on fresh records, clock agreeing with the donor (95.6% within an hour) |
| `conflict.py` | the same with the clock contradicting the donor (47.7%), and the decisions above |
| `finite.py`, `check.py` | the same question in the small clock world of Section 2.7 |
| `REPORT.md` | the full write-up |

```sh
python paper/2.5_time_inside_the_model/conflict.py             # 10 seconds; needs checkpoints/any_source_can_shift
```

The six directions were chosen after the two-direction test failed, so this result is exploratory. `CONFIRM.sha256` holds the hash of `followup.py` as it first ran; since then only the line that finds the trained models has changed.
