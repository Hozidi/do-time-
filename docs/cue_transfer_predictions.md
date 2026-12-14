# Mixed time cues: predictions written before any encoder was trained

Written 12 Dec 2026, 17:16 Algiers time, before training. Code: `causal_worlds/time_cues.py`.

Arms (all supervised on the toy world's true times, then frozen; dose head a + b * estimate fitted once on the
normal clocks-only hospital and reused everywhere):

- A, gaps: clock, delay and sun cues, each place keeping a random subset (clock 0.75, delay 0.5, sun 0.5 per event).
- B, full: the same cues, always all kept.
- C, clock-only: the three existing time encoders (enc_pbreak0.5, enc_time_s1, enc_time_s2). They cannot read the
  report; where the triage clock is absent they get its normal-hospital mean in its place.
- Records-only regression, refitted with labels on the normal hospital of each format (favours it).
- Bayes doctor who knows the hospital's mechanisms and format (the zero of regret).

Hospitals: clocks only (8 shifts as before); clocks + the patient's own "ill for X days" at the peak (shifts s0 to
s3); no triage clock; no triage clock + report (normal only). No hospital records the sun.

Predictions (regret, mean over 3 seeds):

1. No cost. Clocks-only hospitals: A within 0.1 of C on every shift except the swap (s3), and on s3 no worse than
   C by more than 0.5.
2. The report exposes the swapped clock. Clocks + report, s3: A below 0.3. C stays near its clocks-only 1.5 because
   it cannot read the report. The regression stays above 1.
3. The late clock is only half solved. Clocks + report, s2 (triage logged 2 days late): A between 0.5 and 2, below
   C's 3.1. Reason: with a report, a late triage clock and an early peak clock look the same, so about half the
   2-day shift should survive.
4. Clocks + report, s1 (random triage clock): A no worse than C's 0.11.
5. Missing clock. No triage clock + report: A below 0.1. No triage clock alone: A below 0.1.
   C with the mean put in: direction only, A no worse than C. C may cope, because a constant reading that tracks
   nothing looks like the broken clocks it learned to ignore; if so that counts for C, not against A.
6. Gaps matter. B no worse than A by more than 0.1 where every cue it trained on is there (clocks-only and
   clocks + report), and B clearly worse than A in the two formats without a triage clock (it never saw a missing
   clock).

## Added after seeing seed 0 (17:50), not pre-registered

Seed 0 beat prediction 3 (clocks + report, triage clock 2 days late: regret 0.27, not about 1). A late triage clock
and an early peak clock fit the records equally well, so either the encoder has a real reason to prefer the right
one or it simply blames the triage clock. Two hospitals were added to tell these apart: clocks + report with the
peak clock logged 2 days late (s7, the mirror image), and clocks + report with the exposure clock broken (s6).
If the encoder just blames the triage clock, s7 + report should go badly.

Also: arm B never saw a missing sun, and no hospital records the sun, so B is out of its training range in every
hospital. Prediction 6's first half was badly posed; B tests "always all cues" against "gaps", nothing finer.
