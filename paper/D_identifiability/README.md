# Appendix D: what can be identified?

No trained model here. The policies are exact, so nothing below is a learning error.

| File | What it gives |
|---|---|
| `from_observations.py` | Table 3: the ward's parameters estimated from labelled records |
| `wrong_networks.py`, `from_decisions.py`, `cue_weight_readout.py` | Table 4: which wrong networks each test can catch |
| `exact_policies.py`, `criterion_on_exact_policies.py`, `criterion_summary.py` | Table 5: the recovery criterion passes the true network and fails every wrong one |

```sh
python paper/D_identifiability/criterion_summary.py            # Table 5 from the saved results
```
