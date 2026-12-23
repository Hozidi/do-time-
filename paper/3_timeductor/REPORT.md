# Separating the passage of time from a clock update

Two clocks can agree under every regularly sampled history yet disagree when the time between readings changes. Under a stationary finite-state model, collecting one additional kind of observation interval identifies the passage-of-time and readout mechanisms separately. I tested this on 24 pairs of simulated devices. A learned recurrent model then met the decision criterion on every evaluated longer interval. The same result was attainable with a simple frequency estimator.

This is a proof of concept for a temporal capability. The saved neural policies were frozen. The new trainable component was a small recurrent state model. No LLM weights were updated.

## 1. Why the original question is identifiable here

There are six time bins. The true bin advances by one per tick, modulo six. A device has its own six-state phase, synchronised with true time initially. Waiting one tick changes device phase by an unknown row-stochastic matrix W. Refreshing the readout acts by a second unknown matrix R. Reading cannot change true time. The model knows this distinction and learns both matrices.

A snapshot of the device produces two noisy readings, the same emission channels as in the earlier finite experiment. Let E be the 6 by 36 matrix of paired-reading probabilities conditional on device phase. The initial distribution is p. A reference snapshot leaves phase unchanged. After d ticks the next reading includes a refresh. Write K(d) = W^d R. The observable joint distribution of initial and final readings is

    J(d) = Eᵀ diag(p) K(d) E.

**Claim.** If p has positive entries, E has full row rank, K(1) is invertible, and the same W, R and E apply at each step, the two paired-reading distributions J(1) and J(2) identify the dynamics in the given phase coordinates.

**Proof.** Let B be a right inverse of E. Then E B = I. Multiplying the observed joint law on the left by Bᵀ and on the right by B gives diag(p) K(d). Divide each row by its starting probability. Since K(1) = WR and K(2) = W K(1), we obtain

    W = K(2) K(1)⁻¹
    R = W⁻¹ K(1).

The inverse of W exists because WR is square and invertible. For any schedule of gaps d₁, …, dₘ the device transition is the ordered product of the K(dᵢ). This predicts an arbitrary new schedule under the assumptions. The proof is a population statement. It does not guarantee stability with weak sensors or near-singular matrices. The largest exact reconstruction error on these simulated devices was below 3 × 10⁻¹⁵ in row total variation.

**Why the extra interval matters.** For a permutation matrix S, the alternative device W′ = WS and R′ = SᵀR has exactly the same one-tick transition WR. Starting with the same p and E, it therefore has the same law for every sequence of ordinary one-tick readings, however long. K′(2) can differ. In the simulations one device mostly advances between reads and the other mostly catches up at refresh. Both have the same small stochastic errors and a state-dependent remapping. The second interval distinguishes them.

This specifies precisely what is assumed and what must be learned. If the full dynamics were supplied, exact filtering would be sufficient. If only the nominal network were supplied, there would be no way to select the right member of each pair from regular-cadence evidence alone.

## 2. What was trained and tested

1. I replayed the finite behavioural recovery procedure on the archived WardPFN, Qwen‑32B and empirical-count policies separately. Each passed the graph, conditional tables, 648 switch checks and all 35 familiar tasks. The action interface supplies known clamps and mixture arithmetic. Recovery concerns the ordinary three-node clock network. It does not establish that the old encoders already contained W or R.
2. I reused the recovered nominal channels as E and p. I introduced the new device-phase dynamics in a separate simulator. In each of 48 devices the learner received joint frequencies of initial and final reading pairs at gaps of one and two ticks. There were 120,000 independent simulated episodes per gap per device in the primary condition, with the same one-tick draws reused in each matched pair. A smaller condition used 5,000 per gap. This is a large synthetic sample. Neither intermediate device phases nor true time labels entered this new training stage.
3. I estimated the two short-gap transitions by linear inversion and projection onto probability rows. A recurrent model with two learned 6 by 6 softmax matrices started at flat logits. Its objective used cross-entropy for WR against the first transition, WWR against the second, and W applied to the estimated first transition against the second. I trained separate parameters per device. I also computed a direct matrix solution. The code freezes parameters and checks hashes before evaluation.
4. The model receives a sequence of intervals and only the final display pair at decision time. It knows how many real ticks passed, but it must infer the unknown starting phase to tell the actual time. It answers six bin-membership questions and one before-noon question. The exact expected error for each question must fall less than three percentage points above the optimal error for that device and schedule. Tests use exact population probabilities, with no sampling of test labels.
5. I first evaluated all 12 length-two and length-three schedules made from familiar gaps of one and two. I then evaluated three single gaps of three, four or five, and the 21 length-two schedules containing at least one of those new gaps. These are genuine new timing settings generated by the same stationary mechanisms. They do not test a new physical law.

### Primary results with the WardPFN readout

| Method | Known-gap combinations | Schedules with a new gap |
|---|---:|---:|
| Repeat the one-tick transition per elapsed tick | 16.7% | 10.6% |
| Repeat the one-tick transition per read | 58.3% | 50.0% |
| Compose known transitions, repeat the one-tick law for missing gaps | 100% | 8.3% |
| Learned recurrent model | 576/576 | 1,152/1,152 |
| Direct matrix solution | 576/576 | 1,152/1,152 |
| Unrestricted nominal joint distribution with the same dynamics fit | 576/576 | 1,152/1,152 |

A pass does not imply perfect predictions. With new gaps the trained model's mean error was 16.391%, against 16.388% for the optimal policy. Its worst excess on any question was 0.378 percentage points. The Qwen‑32B and empirical-count versions also passed all settings. The smaller WardPFN condition passed all schedules with worst new-gap excess of 1.763 points. These are repeated tests on 48 devices from one constructed family, not independent training studies on 1,152 worlds.

The distinction between action quality and mechanism recovery remains important. On the primary WardPFN condition, 47 of 48 fitted devices had both W and R within 0.035 worst-row total variation. The largest discrepancy was 0.03849. The smaller condition had 5 of 48 below this cut. This is a descriptive comparison to simulator matrices. The new dynamics were learned externally and were not recovered from the original policy by Richens–Everitt.

### A limit applying to any regular-cadence predictor

Suppose either member of a pair could have generated the data, with equal probability, and the learner never saw an interval other than one. For any given question and test schedule, average the two members' joint laws of answer and observation. The optimal error for this mixture minus the mean of the two member-specific optimal errors lower-bounds average excess error for any predictor with that information. If the difference is at least three points, no such predictor can pass for both members. This gives the predictor the benefit of seeing the final readings.

In 531 of the 576 device-pair × new-schedule cases, at least one question met this impossibility condition. The model with the additional calibration interval passed for both members throughout. This is the sharpest comparison in the study. It measures the value of the extra timing evidence.

A second control held elapsed time and number of reads fixed. Schedules (1,2) and (2,1) both have three ticks and two reads. On 24 of 48 devices, even a predictor that knows the device but sees only those totals and the final readings cannot meet the criterion for both orders. The recurrent model passed both. This tests sensitivity to the ordering of events.

## 3. A separate repair on the original 31 interventions

In a post-hoc experiment I trained a second recurrent module from binary decision readouts in the original five familiar settings. It has four command types. Each learns a transition for each display, so the learner is not told which display a particular command affects. It fits the single-command joint distributions by cross-entropy. I represented a command of magnitude m by m applications of the appropriate unit command, and composed the two displays' commands in a fixed order. This encodes the repetition convention. It is the assumption that the original training examples could not identify.

| Source of familiar answers | Familiar settings | New combinations | New magnitudes |
|---|---:|---:|---:|
| WardPFN plus trained module | 5/5 | 4/4 | 27/27 |
| Qwen‑32B plus trained module | 5/5 | 4/4 | 27/27 |
| Counts plus trained module | 5/5 | 4/4 | 27/27 |

The worst excess error was 0.458 percentage points or less. The tests were known from previous runs, so this is a diagnostic repair on previously used settings. The original direct policies still scored zero of 31. The controls show that the recurrent design is sufficient and that an LLM is unnecessary here.

## 4. What it shows

The paper can demonstrate a temporal capability with a matched impossibility result and a constructive model. A static description of the measurement process can leave the time evolution ambiguous. A change of observation cadence makes the missing dynamics identifiable under explicit assumptions. The learned model uses them to predict previously unseen schedules.

A Bayesian fit of the same dynamical model is a valid alternative. The result concerns which temporal evidence makes inference possible. The solver does not establish a unique advantage for a causal graph over a well-specified joint predictor, spontaneous extrapolation by a language model, or successful recovery in the continuous ward.

## Reproduction

Use Python 3.11, NumPy and PyTorch on CPU. The archive includes the finite policy predictions and recovered tables, with no need for the large foundation weights. The original finite decoder and simulator are in the core directory. Run in an extracted copy.

```sh
shasum -a 256 -c PLAN.sha256
python -B recover_static.py
python -B fit.py
python -B score.py
python -B verify_dynamics.py
python -B original_task.py
python -B verify_pulse.py
```

The plan checksum documents the design locally. The matched lower bounds and original-task repair were follow-up analyses. The saved CSVs give every schedule, fitted mechanism errors and decision checks. The independent check recomputes 12,768 primary question risks by propagating each starting state separately.
