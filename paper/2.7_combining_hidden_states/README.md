# Section 2.7 and Appendix E: combining hidden states

**Question.** The agents fail when two familiar faults come together. Does the network still hold the two displays as separate parts? Add up the hidden states of the two single faults, subtract the normal one, and read the answer.

It solves two of the four combinations in WardPFN and none in Qwen.

`interchange.py` runs the arithmetic and the learned subspaces (Geiger et al., 2025), `extra.py` the checks added afterwards, and `REPORT.md` is the full write-up. The plan was fixed and hashed before any held-out result.

```sh
cd paper/2.7_combining_hidden_states
python interchange.py                                          # about 10 minutes on a laptop; needs checkpoints/two_clocks
```
