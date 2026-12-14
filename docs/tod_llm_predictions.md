# Richens & Everitt with language models: predictions written before any training

Written 12 Dec 2026, about 21:20 Algiers time, before the smoke run, the pilot or any training. Code:
`causal_worlds/time_of_day_world.py` (the world, the ideal doctors, the vote), `causal_worlds/time_of_day_llm.py`
(prompts, GRPO, tests, probes), `causal_worlds/time_of_day_run.py` (one agent, start to finish), `modal_tod.py`.

## Design (locked)

- World: one hidden time of day; three hidden sources (hospital time server, sun, the patient's body clock); seven
  cues (clocks A to D on the server, sensor 1 on the sun, sensors 2 and 3 on the body clock). Names anonymous in
  the prompt. Four hourly rounds per record. The schedule is in the prompt (08:00, 17:00, 21:00, within 45
  minutes). One-token answer, yes or no. Reward +1 right, -1 wrong, scored on the true time, never shown.
- Agents: Qwen3-4B-Base with LoRA (r 16), GRPO from reward alone (per-prompt groups of 8 answers, 32 prompts a
  step, lr 1e-4, cosine), up to 400 steps or 35 minutes. Clock-follower: clean world. Robust agent: the training
  family (no break 0.30, window sensor blocked 0.10, one device clock random 0.15, one device clock drifting 1 to
  4 h 0.15, server shifted 1 to 6 h 0.20, patient jet-lagged 3 to 8 h 0.10). Three seeds each.
- Tests: 500 records per ward, frozen agents. Baselines on the same records: aware ideal doctor (knows the ward's
  break: zero of regret), robust ideal doctor (knows only the training family), clean ideal doctor (believes
  nothing breaks), majority vote (every cue one vote), trust the EHR clock.
- Probes (seed 0 of each arm): on 200 normal-ward records, move one cue or one source by -6 to +6 hours and count
  how often the agent answers for the moved time (follow rate).

## Reference numbers from the ideal doctors (error %, 1,500 records per ward)

| Ward | aware | robust ideal | clean ideal | vote | EHR rule |
|---|---|---|---|---|---|
| normal | 2.2 | 2.3 | 2.2 | 2.7 | 4.3 |
| EHR clock drifts +3 h | 2.9 | 2.9 | 32.0 | 4.2 | 42.2 |
| one device clock random | 2.7 | 2.7 | 29.9 | 2.8 | 6.5 |
| server +3 h (four clocks wrong) | 2.7 | 11.3 | 40.5 | 40.3 | 40.0 |
| window sensor blocked | 1.1 | 1.2 | 2.7 | 2.7 | 5.6 |
| patient jet-lagged +6 h | 2.3 | 2.3 | 1.9 | 3.4 | 6.2 |
| held out: EHR clock stuck at 08:00 | 1.3 | 1.3 | 36.9 | 2.7 | 65.1 |
| held out: server frozen at 08:00 | 11.3 | 33.7 | 33.7 | 21.4 | 66.3 |
| held out: server flipped 12 h | 2.3 | 43.5 | 42.0 | 41.5 | 42.9 |
| no window sensor + EHR clock drifts +3 h | 1.9 | 1.9 | 36.5 | 3.7 | 43.3 |
| no window sensor + server +3 h | 2.6 | 42.0 | 43.7 | 43.7 | 43.9 |
| server +3 h and patient jet-lagged +3 h | 1.9 | 15.9 | 43.2 | 42.5 | 42.7 |

Reference follow rates at +-3 h (1 = follows the moved cue, 0 = ignores it), 200 normal-ward records, counting
only records each agent answers correctly before the intervention (see the change note at the end):

| Moved | robust ideal | clean ideal | vote | EHR rule |
|---|---|---|---|---|
| one clock alone (A, B, C or D) | 0.00 | 0.31 | 0.00 to 0.01 | 0.97 for A, 0.00 otherwise |
| all four clocks (the server) | 0.13 | 0.99 | 0.99 | 0.97 |
| sensor 1 (window light) | 0.77 | 0.01 | 0.01 | 0.00 |
| sensor 2 or 3 alone | 0.00 to 0.01 | 0.00 | 0.01 to 0.02 | 0.00 |
| sensors 2 and 3 (the body clock) | 0.01 | 0.00 | 0.03 | 0.00 |

Note on sensor 1: in the training family the window sensor never lies except by going dark, and it is precise, so
the robust ideal doctor trusts it over four clocks that agree with each other. An agent trained on that family
should too. This is the same lesson as the swap cost in the cue experiment: an agent learns the causal structure its
shifts exercise, and treats as infallible what never broke.

## Predictions (mean over 3 seeds unless stated)

1. Normal ward: both arms within 3 points of the clean ideal (at most about 5 %).
2. Server +3 h, the ward that beats the vote: robust agent at most 20 %; clock-follower and vote at least 35 %.
   This is the headline.
3. EHR clock drifts +3 h: robust agent at most 8 %; clock-follower clearly worse (at least 15 %).
4. Patient jet-lagged +6 h, window sensor blocked, one device clock random: robust agent at most 8 %.
5. Held out, EHR clock stuck at 08:00: robust agent at most 8 %; clock-follower at least 25 %.
6. Held out, no window sensor + EHR clock drifts +3 h: robust agent at most 8 %.
7. Limits, predicted failures for both arms (at least 25 %): server frozen, server flipped 12 h, no window sensor +
   server +3 h. A result better than the robust ideal doctor here would mean a bug, not a success.
8. Probes (seed 0): the robust agent's nine follow rates are closer (mean absolute difference) to the robust ideal's
   than to the vote's, the clean ideal's or the EHR rule's; the clock-follower's are closer to the clean ideal's,
   the vote's or the EHR rule's than to the robust ideal's. In particular the robust agent follows a lone clock at
   most 0.2 and the four clocks together at most 0.5, and the clock-follower follows the four clocks together at
   least 0.8.

## Pilot go / no-go (robust arm, 60 steps)

Go if the mean sampled reward over the last 20 steps is at least 0.1 above that of the first 10, and the answer
entropy has not collapsed to zero with greedy accuracy near 0.5 (always-yes or always-no). The pilot also measures
seconds per step, which fixes the step budget of the real runs within the $10 cap. If reward rises but the server
ward stays near 40 % error, the agent has learned the clocks but not the sensors yet: then we decide together
between more steps and naming the sensors.

## Change made after the smoke run (12 Dec, 21:45), before the pilot or any real training

The smoke run (Qwen3-0.6B, 3 steps: an untrained model) showed the same follow rate, 0.58, for every probe. The
first definition counted every record where the true and the moved time call for different answers, so an agent
that ignores a cue scored its own error rate there, not 0. The follow rate now counts only records the agent
answers correctly before the intervention. The reference rates above are recomputed with it (they moved by at most
0.05). No prediction was changed.

## Correction to the collapse check (12 Dec, about 21:50), written while the pilot runs

Written after seeing only the pilot's step-10 log line, before its end. The collapse check above is mis-stated.
In training about 34 % of snapshots fall inside a dose window, so always-no has greedy accuracy about 0.66 and mean
reward about +0.32, and always-yes about 0.34 and -0.32; neither sits near 0.5. Always-no alone would pass the reward
criterion. The check now reads: no go if greedy accuracy over the last 20 steps is not clearly above 0.66, or if the
normal ward's error is near 34 % (the always-no error there). The budget cap is now $12, not $10.

## Pilot 1 result, and the change it led to (12 Dec, about 22:15), before pilot 2

Pilot 1 (run 20261212-214249-tod-pilot, robust arm, Qwen3-4B-Base, lr 1e-4, about 13 s a step): greedy accuracy rose
from 0.28 to 0.70 by step 20, but the answer entropy was 0.00 from step 20 on, and greedy accuracy then sat at 0.63
to 0.70 over steps 20 to 40, the always-no score (0.66). No go. The cause: with 34 % of snapshots inside a window, the
best answer that ignores the record is always "no", and the policy reached it in about 15 steps, before it had
learned anything from the record. Once every group of eight answers agrees, every advantage is zero, so GRPO learns
nothing more. Scaling the reward cannot fix this: group-normalised advantages are the same for any two reward values.

Changes, all made before pilot 2:

1. Training draws are balanced: half the snapshots of each batch fall inside a window (the time is redrawn until it
   lands on the wanted side; the break is drawn as before, independently of the time). No answer that ignores the
   record then beats another.
2. The learning rate goes from 1e-4 to 5e-5.
3. A guard stops training once, from step 20, the last 10 steps average answer entropy under 0.05 with greedy
   accuracy under 0.75, and skips the probes for such an agent, so a collapsed run costs little.
4. The test wards are unchanged (natural prior), and every ward table gains an "always no" row.
5. The ideal doctors used as references are now the ones matched to balanced training: they dose when the natural
   posterior chance of being inside a window is above P_IN (about 0.34) rather than above 0.5. Their tables follow
   (examples/tod_reference_tables.py --balanced). The predictions above are unchanged; where one quotes a reference
   number, the balanced reference below applies.

Error (%) at the balanced prior, 1,500 records per ward:

| ward | aware Bayes | robust Bayes | robust Bayes, jet lag in training | clean Bayes | majority vote | trust the EHR | always no |
|---|---|---|---|---|---|---|---|
| normal | 2.5 | 2.7 | 2.8 | 2.5 | 2.7 | 4.3 | 33.1 |
| EHR clock drifts +3 h | 3.5 | 3.5 | 3.5 | 32.0 | 4.2 | 42.2 | 32.9 |
| one device clock random | 3.1 | 3.1 | 3.1 | 30.0 | 2.8 | 6.5 | 35.3 |
| server +3 h (four clocks wrong) | 2.9 | 12.9 | 12.2 | 40.5 | 40.3 | 40.0 | 32.1 |
| window sensor blocked | 1.3 | 1.4 | 1.4 | 2.9 | 2.7 | 5.6 | 35.7 |
| patient jet-lagged +6 h | 2.7 | 13.4 | 2.7 | 2.5 | 3.4 | 6.2 | 35.0 |
| held out: EHR clock stuck at 08:00 | 1.7 | 1.7 | 1.7 | 36.7 | 2.7 | 65.1 | 34.9 |
| held out: server frozen at 08:00 | 12.5 | 33.7 | 33.7 | 33.7 | 21.4 | 66.3 | 33.7 |
| held out: server flipped 12 h | 2.6 | 41.3 | 44.0 | 41.7 | 41.5 | 42.9 | 32.5 |
| no window sensor + EHR clock drifts +3 h | 2.3 | 2.3 | 2.3 | 36.0 | 3.7 | 43.3 | 35.9 |
| no window sensor + server +3 h | 3.1 | 37.3 | 41.1 | 43.6 | 43.7 | 43.9 | 34.3 |
| server +3 h and patient jet-lagged +3 h | 2.3 | 16.6 | 16.6 | 43.2 | 42.5 | 42.7 | 34.9 |

Follow rate at +-3 h at the balanced prior, 1,000 normal-ward records:

| probe | robust Bayes | clean Bayes | majority vote | trust the EHR |
|---|---|---|---|---|
| clock A alone | 0.00 | 0.27 | 0.00 | 0.97 |
| clock B alone | 0.00 | 0.27 | 0.00 | 0.00 |
| clock C alone | 0.00 | 0.27 | 0.01 | 0.00 |
| clock D alone | 0.00 | 0.27 | 0.01 | 0.00 |
| all four clocks (the server) | 0.08 | 1.00 | 0.98 | 0.97 |
| sensor 1 (window light) | 0.76 | 0.01 | 0.01 | 0.00 |
| sensor 2 (cortisol) alone | 0.00 | 0.00 | 0.00 | 0.00 |
| sensor 3 (temperature) alone | 0.02 | 0.00 | 0.01 | 0.00 |
| sensors 2 and 3 (the body clock) | 0.02 | 0.00 | 0.01 | 0.00 |

## Pilot 2 result, and the switch to outcome training on Qwen3-14B (12 Dec, about 22:35), before pilot 3

Pilot 2 (run 20261212-221907-tod-pilot, robust arm, Qwen3-4B-Base, GRPO, balanced draws, lr 5e-5): greedy
accuracy rose from 0.50 to 0.73 by step 36, but the answer entropy fell to 0.05 and the guard stopped it there. On
100 records per ward the agent erred 24 % in the normal ward (always no: 31 %), 46 % with the EHR clock drifting
(the EHR rule: 52 %) and 40 % with the server shifted (the vote: 42 %): it had learned to read clock A, roughly, and
not the sensors. The guard's line was wrong (0.75, set for the natural always-no score of 0.66; with balanced draws
always-no scores 0.5); it now sits 0.1 above the always-no score of the draws in use. The run had nearly stalled anyway.

Both pilots stalled the same way. For a yes/no answer scored +-1, the reward of the answer given reveals the right
answer, so GRPO carries exactly the information of training on the outcome; but GRPO learns only from records whose
eight sampled answers disagree, and once the policy is sure, its confident mistakes teach it nothing. Changes, made
before pilot 3:

1. The objective is the outcome itself: minus the log-probability of the right answer, on every record ("outcome
   training"). The label is whether the dose would be on time at the hidden true time, the same quantity the reward
   was computed from; no ideal doctor's decision is used, and the agent never sees the true time.
2. Training draws go back to the natural prior (balanced draws were a fix for GRPO; the log-loss does not collapse
   onto the majority answer), so the reference tables written before the smoke run apply again, as pre-registered.
   The balanced tables above stay as the record of the GRPO pilots.
3. The model is Qwen3-14B-Base (LoRA r 16, lr 1e-4) on an H100, at the user's request for a larger model. The
   budget rises to $22.
4. Predictions 1 to 8 are unchanged.


## Pilot 3 result (12 Dec, about 23:10), before the full run

Pilot 3 (run 20261212-230256-tod-pilot, robust arm, Qwen3-14B-Base, outcome training, 40 steps at 3.8 s, $0.25):
greedy accuracy 0.28, 0.49, 0.70, 0.77, 0.79 at steps 1, 10, 20, 30, 40, still rising; answer entropy 0.63 to 0.45.
On 100 records per ward the agent erred 19 % in the normal ward (always no 31 %), 50 % with the EHR clock drifting
(the EHR rule 52 %) and 42 % with the server shifted (the vote 42 %): after 1,280 records it reads clock A, roughly.
Go, by the criteria as corrected: training accuracy clearly above 0.66, normal ward well under always-no. Full run:
both arms, seeds 0 to 2, 22 minutes of training each (about 350 steps), probes on seed 0, $3.40 cap per agent.

## Full run result, and the gated continuation (12 Dec, about 23:55)

Full run (run 20261212-230924-tod, Qwen3-14B-Base, outcome training, about 380 steps, $13.76). Regret in error points
against the doctor who knows the break, over the training breaks: robust seeds 0, 1, 2 at most 2.0, 2.6, 2.6 on the
leaf breaks and 32.0, 28.0, 41.2 with the server +3 h; clean seeds up to 17 to 33 on the leaf breaks and about 42 with
the server; the vote 2.2 and 42.0; the robust ideal 0 and 9.2. Predictions 1, 3, 4, 6 and 7 hold; prediction 2 (the
headline) fails (31.6 to 44.8 %, two seeds beat the vote's 45.6 %); prediction 5 fails for the clock-follower (4.8 to
8.8 %, not at least 25 %: it averages the clocks); prediction 8 holds for the clock-follower and fails for the robust
agent (seed 0 follows the four clocks together 0.66 and the window sensor 0.16, closer to the vote than to the robust
ideal).

The design had no behavioural gate, and it needed one: Richens & Everitt bind only an agent whose regret is small
under every shift in the family, so probes of an agent that is not are no test of the theorem. The gate below was
written after this table was seen, so it is post hoc; it is fixed before the continuation is launched.

Gate: on 200 held-out records of each of the six kinds of training break (the same records at every check, seed
4242), the agent's accuracy must be at least the robust ideal doctor's minus 0.03. The robust ideal is the reference
because a single policy that is not told the break cannot beat it (its own regret against the doctor who knows the
break is 9.2 points with the server shifted). Only certified agents are probed; an agent that is not certified
within its budget is reported as not certified, its probes unread.

Continuation (run tag -cont): the three robust agents, from their checkpoints in run 20261212-230924-tod (left
untouched), outcome training (supervised on whether a dose would be on time), learning rate restarted at 1e-4,
server breaks drawn half the time instead of a fifth (the family's support unchanged), gate checked every 60 steps,
training stops at certification or after 15 minutes, probes on every certified seed, $2.40 cap per agent.

## World 2: every intervention leaves its own mark (13 Dec, about 01:20)

The continuation (run 20261212-235401-tod-cont, $4.68) certified no agent: at the last check the worst kind of break
was 0.80 against 0.89 (server, seeds 0 and 2) and 0.905 against 0.99 (window blocked, seed 1). One agent reached 18 %
in the server ward but rose to 6 % normal, 10 % jet lag and 7.8 % window blocked: regret moved between interventions.

Diagnosis (examples/tod_attainability.py, CPU). Richens & Everitt bind an agent whose regret is low under every
intervention in the family, regret measured against the best policy for that intervention (the doctor who knows it).
In world 1 no single policy can get there: the best one, the robust ideal, is 15.6 points behind on server breaks
(500 records per intervention), 14 to 27 points at night. At night a world-1 record (the last 3 hours) holds no
daylight round, and a server offset of any size cannot be told apart, within the 45-minute window, from the patient's
own body clock. A server break leaves no mark of its own on what the agent reads. So the theorem's premise cannot be
met in world 1 by any agent, and no probe there tests it.

World 2 changes only what a record shows: a server is wrong by a whole number of hours, 1 to 6 (a time-zone or
daylight-saving error: the minutes stay right), and a record holds 7 rounds, 12, 9, 6, 3, 2 and 1 hours ago and now,
so it reaches daylight. Each training intervention then leaves its own mark: one clock off the other three (a device);
four clocks that agree with each other but sit exactly k hours off the sun in the daylight rounds (the server); a
window sensor near 0 in daylight rounds (blocked); a body off both the sun and the clocks (jet lag). The best single
policy is then at most 0.8 points behind the doctor who knows the intervention, on every intervention; the cue vote
stays 41 points behind on server breaks (figure docs/time_of_day_scm_world2.png).

Gate in world 2, Richens & Everitt's own condition: on 200 held-out records of each of the six kinds of training
intervention (seed 4242), accuracy at least that of the doctor who knows the intervention minus 0.03
(certify(..., reference="aware")).

Learned agents in world 2, CPU, run after world 2 was designed (examples/tod_learning_curve.py; not pre-registered):
gradient-boosted trees trained on 12k, 25k, 50k, 100k and 200k outcomes have worst regret 9.0, 4.5, 4.0, 4.0 and 1.5
points: only the 200k agent clears. Its probes at +-3 h: four clocks together 0.06, window light 0.95, a lone clock
0.02 at most, body 0.01; the robust ideal's: 0.00, 0.97, 0, 0.00. Probe distance to the ideal is 0.02 to 0.04 for
every tree agent, cleared or not, in both worlds; the world-1 language-model agent (seed 0) sat at 0.13 from the ideal
and 0.06 from the vote. Clearing the bound is what licenses reading the causal model from behaviour (the theorem's
direction); below it behaviour is unconstrained, and both kinds occur (trees close to the ideal, the LLM close to the
vote).

## The language model in world 2, within the remaining budget (13 Dec, about 01:50), before it runs

A first world-2 run (Qwen3-14B-Base, H100) was cancelled by the user at step 110 (about $1); its one check, at step
100 after about 3,200 outcomes, had the server kind at 0.53 against 0.985 for the doctor who knows it.

The learning curves say the binding constraint is data: trees clear the bound only at about 200,000 outcomes. A 14B
model cannot see that many within the budget; Qwen3-1.7B-Base on an L4 can, over a night. Plan: a pilot (about
12 minutes, $0.35 cap) to measure seconds per step and check that it learns; then one robust agent, outcome training,
world 2, never shown the true time, checked against Richens & Everitt's bound (within 3 points of the doctor who knows
the intervention, on all six kinds of training intervention, 200 held-out records each) every 400 steps, stopping the
moment it clears; probes only if it clears; $6.30 cap. If it does not clear, it is reported as not cleared, with its
regret at every check as its learning curve. Prediction, honestly uncertain: it clears if a 1.7B model learns from
outcomes about as efficiently as the trees did; the neural net on 200,000 outcomes reached 6 points.

## Revised budget for the language model in world 2 (13 Dec, about 19:05), before it runs

Experiment D and its follow-ups spent most of what was left, so the plan above runs with smaller caps: what remains
is about $4.65 (an estimate from the logged runs; the Modal billing page is the authority). Pilot: Qwen3-1.7B-Base on
an L4, robust arm, world 2, up to 400 steps or 12 minutes, gate checked at step 200, $0.35 cap. Go if greedy
accuracy over the last 20 steps is clearly above always-no (0.66) and still rising; the pilot's seconds per step then
fix the main run's step count (32 outcomes a step). Main run: one robust agent, outcome training, gate every 400
steps against the doctor who knows the intervention (within 3 points on all six kinds of training intervention,
200 held-out records each), stopping the moment it clears, probes only if it clears, $3.90 cap (about 3.8 hours of
L4). Everything else as above, including the prediction: honestly uncertain, and less likely to clear than under
the $6.30 cap, since the trees needed about 200,000 outcomes and the neural nets of Experiment D, trained from
scratch, needed 2 to 5 million.
