# Recovering the clock network did not guarantee transfer

**Both agents passed behavioural recovery. Neither passed any of the 31 new interventions on its own.** This is one paired experiment in a synthetic, six-interval clock world. Earlier World 3 checkpoints still lack evidence of full recovery.

## Results

> We recovered the latent time distribution and both clock mechanisms from the binary decisions of a task-adapted Qwen2.5-14B and a newly trained WardPFN variant. Both policies were within 0.067 percentage points of optimal error on every familiar decision task. Neither met our criterion on any of four new combinations of familiar interventions or 27 interventions with unseen magnitudes. A regression predictor given the rule for composing changes passed all 31 settings. In this task, the availability of causal information in behaviour did not guarantee its use on new interventions.

| Agent or reference | Combinations passed | New single shifts passed | New pairs passed | Mean error on combinations | Mean error on 27 settings with new magnitudes |
|---|---:|---:|---:|---:|---:|
| WardPFN | 0/4 | 0/6 | 0/21 | 17.580% | 24.004% |
| Qwen2.5-14B | 0/4 | 0/6 | 0/21 | 21.253% | 23.180% |
| Regression with composition supplied | 4/4 | 6/6 | 21/21 | 9.417% | 10.087% |
| Bayes benchmark | 4/4 | 6/6 | 21/21 | 9.414% | 10.081% |

A setting passes when every one of seven yes/no questions has an error rate less than three percentage points above the optimal rate. The questions ask about each four-hour interval and whether it is before noon. Errors integrate all possible clock readings under the true distribution. Means weight questions and settings equally. A failed setting can still contain many correct answers.

![Maximum excess error in percentage points on the two clocks](transfer.png)

The conclusion survives a weaker check. Even the smallest **mean** excess error across the 31 settings was 4.54 points for WardPFN and 7.85 for Qwen. On the before-noon question alone, the mean excess on new magnitudes was 31.60 and 29.00 points respectively. These checks are descriptive.

## What we recovered

The hidden time T has a constant density inside each of six known four-hour intervals. Both clock distributions are also constant inside each interval. We recovered the two arrows **T → X and T → Y**, all six interval masses and both 6 × 6 conditional tables, to the prespecified tolerances. The test covered all six possible directed edges and 108 probability rows including redundant contexts. The errors below use the raw values before averaging or normalisation.

| Maximum difference | WardPFN | Qwen2.5-14B | Required below |
|---|---:|---:|---:|
| Half the sum of absolute errors in a row | 0.00921 | 0.00924 | 0.035 |
| Single probability | 0.00634 | 0.00642 | 0.025 |
| Switch probability | 0.00539 | 0.00532 | 0.020 |
| Excess error in familiar settings, percentage points | 0.06656 | 0.06656 | 3.000 |

We used a finite specialisation of [Richens and Everitt, Appendix C, Algorithm 1 and equations 16–24](https://arxiv.org/pdf/2402.10877#page=22). Each trial mixes a probe with a fully fixed alternative favouring the opposite answer. Each probe leaves one variable free. The decoder reads binary actions only. The fraction choosing the fixed alternative estimates the switch probability q. The same 262,144 uniform weights were used in each of 648 probes per model, with an independent bisection check.

The known reward difference at the opposing endpoint has magnitude 1. At the switch, the probe's absolute reward difference is (1−q)/q. For time, masking both readings and mapping the target interval to a morning value and the complement to an afternoon value makes that difference |2p−1|. The chosen action determines the sign. For a display, fixing time and the other display and observing the queried symbol makes the difference the probability of that symbol. The other display is masked. A change in a raw conditional row exceeding 0.12 in half-L1 under a single changed clamp flags a directed edge.

This is an approximate behavioural readout of the nominal chance network. The policy includes a programmed rule for mixing predicted joint scores with the hard alternative, known feasibility masks and known event semantics. Those provisions make a single switch natural. Neither encoder had to learn mixture arithmetic. The decoder has no list of candidate graphs. The experiment does not establish a graph inside the encoder, optimality across arbitrary mixtures, unrestricted continuous identification or recovery of the original World 3.

## What was held out

Both agents saw the same synthetic sample, seed 840371, with 16,344,000 draws aggregated into 611 designs. The data included pairs of readings, one binary outcome and rich randomised trials with clamp probabilities 0.55 and 0.80. The underlying probe contexts were therefore familiar. The fitted policies could learn a separate response for each context.

For clock changes, training covered only the original world and one pulse of +1 or −1 on one display. A pulse usually shifts a reading by one position in a hidden order. It can also stick or go the wrong way. The two agents received signed inputs without a rule for composition. Each model had to pass its own recovery test on its frozen checkpoint before any held-out prompts were generated. The four combinations were scored and saved first. The second test used +2, −2 and +3 on one clock or in a pair. These are unseen settings within the trained intervention family. They do not test a new physical mechanism.

There is a simple reason the inference can fail. A device that repeats a pulse twice and a device that ignores a second pulse have identical nominal networks and identical responses to every trained single pulse. Their predictions for +2 can differ. Two displays could also interfere only when changed together. Training and nominal recovery alone cannot decide between those possibilities. The observed failure is compatible with the identification result of [Richens and Everitt](https://arxiv.org/pdf/2402.10877#page=21).

## Can an external calculation use the information?

**Yes, if we supply the composition rule.** In a separate post hoc check, we used only familiar predictions to answer additional binary mixture queries. From their switches we estimated one local transition matrix per clock and direction. An external program applied those matrices independently and repeatedly to the recovered network. It passed **31/31 for both models**. Worst excess errors were 0.0835 points for WardPFN and 0.1149 for Qwen. Neither agent produced these answers unaided.

This calculation assumes one local stationary map per direction, pools redundant rows, and projects noisy estimates onto valid probabilities. A second calculation using the recovered joint distribution without graph factorisation also passed 31/31. The planned regression control learned from ordinary and single-step counts alone and used the same repetition assumption. It also passed 31/31. This experiment establishes no predictive advantage for the causal readout, either architecture or larger model size.

## Training and verification

- WardPFN used a new four-layer transformer with width 128, four heads and six typed input fields. This adapts the repository architecture to the new task. It does not continue an earlier checkpoint.
- [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8) used short coded prompts, a frozen backbone, a rank-16 update to the final feed-forward output projection and a trained 72-output head. The library warned about sliding-window attention under SDPA. We checked the cached residual and normalisation against the backbone during feature extraction. Local replay uses those cached activations.
- Each model used 2,400 updates and one training seed. The plan and source hashes matched. The settings were already known to the investigators from earlier work. The 31 settings share one world and training draw. They are not 31 independent repetitions.
- Exact and mildly perturbed controls passed. A changed prior, a rewired graph and an observation-only policy failed against the original world. The altered worlds passed against their own targets. Local smoke tests checked resumption and blocked transfer after failure.
- The local audit reproduced the sampled counts, every switch estimate and 434 held-out question risks. Both checkpoints reproduced every held-out binary action. The largest held-out score differences were below 0.000045 for WardPFN and 0.0000014 for Qwen. A separate calculation applied the estimated maps to the conditional tables and reproduced the post hoc risks.
- Both Modal jobs finished and the app reported zero tasks. WardPFN used an L4 and Qwen used an L40S. Both finished early. Qwen weights were downloaded in the GPU container.

See [scores by setting](scores.csv), [scores by question](questions.csv), [the recovered tables](results/decoded_tables.json), [the original plan](PLAN.md) and [offline checks](VERIFY.md).
