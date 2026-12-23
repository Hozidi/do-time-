# Training the models again

These scripts run on [Modal](https://modal.com) GPUs. Nothing else in the repository needs them, because the trained weights are in [checkpoints](../checkpoints).

| Script | Trains | Paper |
|---|---|---|
| `train_ward.py` | WardPFN, Single and Clean, and the models that learn from decisions alone | Table 1, Figure 6 |
| `train_ward_controls.py` | the control encoders and the decision models that start from them | Figure 6 |
| `train_any_source.py` | the eight models of the ward where any source can shift | Figure 2, Section 2.6 |
| `train_appendix_E.py` | the larger ward models | Appendix E |

The agents of Section 2.7 have their own launcher in [2.7_network_recovery](../paper/2.7_network_recovery).
