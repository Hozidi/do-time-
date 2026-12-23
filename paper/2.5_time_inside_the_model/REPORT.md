# Does WardPFN represent time internally?

**The strongest evidence comes from the six time-supervised continuous ward models.** An estimate of the hour can be read from their hidden activations, and editing a small part of those activations changes the predicted hour and the resulting decision. The two-clock WardPFN also carries a reusable code for a time bin supplied in a prompt. The Qwen-14B result is much weaker. These experiments concern time of day. They do not show that an encoder learned a general law of temporal evolution.

## 1. The two-clock WardPFN and Qwen-14B

### A limitation that follows from the architecture

In ordinary use, the network gets the question and the fault plan. It produces a table of 72 scores for a binary answer and 36 possible display pairs. The actual readings select two entries **after** the network has finished. The prompts with fixed symbols in the recovery procedure describe experimental assignments. Treating them as observations of a naturally generated clock would change the meaning of the query.

For fixed question and plan, the hidden state is the same for all realised readings. It cannot distinguish the realised time of two individual cases. With the specified prior and no readings, the most likely bin has probability 24%. The tables can still encode the whole rule relating readings to time. I extracted the six conditional bin probabilities at each reading pair and normalised across the six separately answered questions. On the five familiar settings, equally weighted, the most probable bin was correct 76.48% of the time for WardPFN and 76.46% for Qwen. The Bayes optimum was 76.48%. This is an external readout across questions.

### Can changing a supplied time change the effect on a different display?

I used familiar prompts fixing the time bin and one display while predicting the other. Consider changing from bin 0 to bin 1, both before noon. I measured that change in the model's final hidden state when Y was free. I then added the average change to a prompt where X was free, leaving the question and the fixed display untouched. I excluded the target's fixed symbol when averaging the five source contrasts. I repeated the test in both directions. Every edit stayed on the same side of noon. The allowed output entries and the correct yes/no answer were therefore identical across the edit. No weights were changed.

| Test | WardPFN | Qwen-14B |
|---|---:|---:|
| Explicit time decoded across display roles by nearest centroid | 72/72 | 31/72 |
| Correct most likely symbol after the cross-display edit | 142/144 | 32/144 |
| Correct mode after applying a change to the wrong bin of the same half-day | 1/144 | 13/144 |
| Correct mode with untrained control components | 24/144 | 29/144 |
| Mean total variation to the target display distribution after the edit | 0.0814 | 0.5616 |
| Edited distributions within 0.035 total variation of the target | 54/144 | 0/144 |
| Real destination prompts within 0.035 | 144/144 | 144/144 |

The 144 comparisons comprise two display roles, six starting bins, two different destinations in the same half-day and six fixed symbols. They reuse prompts and one checkpoint per model. WardPFN's two directions gave 70/72 and 72/72 correct modes. Qwen gave 16/72 in each. The weight control uses one fresh random WardPFN or the cached pretrained Qwen features with new adapter and prediction head. A separate implementation verified the results with a direct slice of the unmasked logits and independently specified reference tables.

**Interpretation.** WardPFN reuses information about the supplied bin across two display mechanisms. This intervention shows that a time label influences the head. It does not show that the model infers an individual patient's time before seeing the readings. The full distributions are less accurate than the most likely symbols suggest. This test gives little evidence of an equivalent code at Qwen's tested site. It cannot exclude a nonlinear code or one in an earlier layer.

## 2. The separate continuous ward models

These WardPFNs see seven rounds of individual and peer readings. They were explicitly trained with true time labels. Their final head receives both a 128-dimensional internal vector and a direct copy of the raw features. This permits an intervention on the hidden vector with all raw features held fixed.

**Decodability.** On 14,000 synthetic records I fitted a linear map from each fixed representation to sine and cosine of time. Across 7,000 separate records representing seven familiar conditions, the mean absolute circular errors were 9.1–11.8 minutes across the six trained encoders, 32.3 minutes on a random encoder, and 50.6 minutes for a linear decoder on raw features. The models' own posterior circular means had 2.0–2.3 minutes of error on this particular test. The observations were grouped in wards of 25. This is an in-family diagnostic.

**Causal involvement.** Swapping the two directions used by the linear time decoder barely affected the frozen model's own answer. I then fitted a different, exploratory model of how hidden activations vary with time. I regressed the 128 activations on the first three sine/cosine harmonics of hour and seven ward-condition indicators. I orthonormalised the six time coefficient vectors. For a recipient state h, donor state g and basis U, the replacement is h + UUᵀ(g − h). No decision labels were used to select these directions. The choice of six directions followed the initial two-direction test.

**New donor check.** In 5,000 independent simulated recipient–donor record pairs, the recipient's server was off by d hours and the unrelated clean donor was observed at the time the server suggested. In a further 5,000 pairs the donor was observed at the opposite time shift, so the recipient clock and donor explicitly disagreed. Each d in ±2, ±3, ±4, ±5 and ±6 was used 500 times. All sizes were familiar in training. The six checkpoints share each test set. The percentages below average across checkpoints.

| Edit with raw input held fixed | Within one hour of donor when clock agrees | Within one hour when clock conflicts |
|---|---:|---:|
| No edit | 0.04% | 0.003% |
| Six random directions | 0.04% | 0.00% |
| Six fault-related directions | 0.70% | 0.56% |
| Same edit length with coordinates scrambled | 0.51% | 0.36% |
| Six time-related directions | **95.57%** | **47.65%** |
| Entire 128-dimensional vector | 99.97% | 49.32% |

In the stricter conflict test the time edit moved the estimate within one hour of the donor on 37.2–53.6% of pairs across models. The mean absolute error to donor time was still 3.88 hours. When the correct scheduled action changed, the time edit produced the donor action on 89.54% of those 1,661 cases, versus 5.74% with shuffled coordinates. The one-hour result was 47.0% even among pairs requiring the same action. As a negative control, replacing the same coordinates with an independent clean donor at the original time kept the prediction within one hour of that original time in 83.1% of cases. The imperfection of this control matters.

The edit therefore has a selective effect on the model's output. Other information still influences it, and patched states may be unlike ordinary activations. I would describe this as evidence of an internally used, distributed representation of time of day. I would leave open whether it is a unique causal variable or a general representation of time. The effect comes from supervised models and does not establish that decision-only training produced it.

## Reproduction

The initial plan and the fresh donor plan have local hashes. The six-dimensional search, conflict condition, geometry and fresh-weight controls are follow-ups. These checks are exploratory, with no external preregistration. The commands are in [README.md](README.md).
