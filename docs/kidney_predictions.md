# Kidney stage as a hidden time: predictions, written before the real data are opened

Written 13 Dec 2026, about 20:55 (Algiers). At this point the ARK files have been read for their column names and
their SAS code only; no measured GFR has been computed and no ARK outcome has been looked at.

## The synthetic world (causal_worlds/kidney_world.py, causal_worlds/kidney_time.py)

Built only from published physiology, never fitted to ARK. Hidden: GFR. Clocks: creatinine (mass balance: generation
from body size, Ix et al. 2011 equation D without race, over filtration plus tubular secretion of about 15 %) and
cystatin C (the CKD-EPI 2012 cystatin equation inverted). Interventions, each on one clock: trimethoprim (blocks a
share of creatinine secretion; Delanaye et al. 2011), steroids (raise cystatin C; Zhu et al. 2019), diet (scales
creatinine generation). Residual noise set so that the CKD-EPI 2021 equations have their published accuracy on normal
synthetic patients (P30 87.5 % creatinine, 91.3 % creatinine plus cystatin C; published about 87 % and 91 %).
Over time: an 18-month non-linear decline, acute injuries with partial recovery (a changed time), courses of
trimethoprim and steroids and persistent diet changes (broken clocks); within-person noise from biological variation
studies (creatinine about 6 %, cystatin C about 4.7 %).

## Synthetic results already seen before this file (not predictions)

Single visit (results_kidney_attainability_single.json): the call "GFR below 60" is attainable (best single reader
within 0.8 points of the doctor who knows the intervention on every kind); the exact stage is not (diet, 6.2 points).
At a single visit a reader that never saw a break is within about a point of one that did: breaks of 15 to 50 % are
the size of between-person noise. Hence the main kidney result is over time, where person-level factors are stable.

## The real-data check on ARK (secondary, single visit)

Data: ARK Consortium iohexol study (Fabian et al. 2022), arkinput_final.csv, N = 2578; measured GFR computed with
ARK's own method (slope-intercept on the 2, 3 and 4 hour samples, dose 755 mg/mL times syringe weight / 1.406, Haycock
BSA, Brochner-Mortensen correction), checked against their output file before use.

Readers, none fitted to ARK: CKD-EPI 2021 creatinine; CKD-EPI 2021 creatinine-cystatin C; CKD-EPI 2012 cystatin C;
the synthetic world's Bayes reader across the family of interventions, with and without body size.

Metrics, on participants with both creatinine and cystatin C (primary) and on all for creatinine-only readers: P30,
median bias (estimate minus measured), stage accuracy, accuracy of the call "GFR below 60".

Predictions:
1. CKD-EPI 2021 creatinine overestimates measured GFR in ARK (median bias above zero), as the ARK paper reports.
2. The synthetic Bayes reader with body size beats CKD-EPI 2021 creatinine-only on P30 and on the below-60 call.
3. No claim against CKD-EPI 2021 creatinine-cystatin C: the single-visit attainability result says a single visit
   cannot separate low creatinine generation from raised cystatin C at the stage level, so this comparison is open.
4. Using body size helps the Bayes reader (P30) relative to the same reader without it.

One evaluation, no tuning afterwards. Any result is reported, including a loss on prediction 2.

## Results (13 Dec, about 21:10), after the predictions above

Measured GFR reproduced exactly with ARK's method (2578 participants; largest difference from their output file 0.0).
Measured GFR: median 81, 19.4 % below 60, 3.8 % above 130. Primary sample: 2433 with creatinine and cystatin C.

| Reader (none fitted to ARK) | P30 | median bias | stage accuracy | below-60 call |
|---|---|---|---|---|
| CKD-EPI 2021 creatinine | 60.1 | +15.1 | 47.1 | 82.0 |
| CKD-EPI 2021 creatinine-cystatin C | 70.1 | +7.0 | 52.6 | 82.4 |
| CKD-EPI 2012 cystatin C | 70.4 | -0.9 | 48.8 | 78.0 |
| synthetic-world Bayes reader, with body size | 74.1 | +2.0 | 53.1 | 81.3 |
| synthetic-world Bayes reader, without body size | 75.9 | +1.7 | 54.8 | 81.6 |

1. Confirmed: CKD-EPI 2021 creatinine overestimates measured GFR in ARK (median bias +15.1; P30 60 %).
2. Half confirmed: the synthetic Bayes reader beats CKD-EPI creatinine on P30 (74.1 against 60.1) but not on the
   below-60 call (81.3 against 82.0).
3. Open, as stated: against creatinine-cystatin C it is better on P30 and bias, slightly worse on the below-60 call.
4. Refuted: body size did not help (74.1 with, 75.9 without). The creatinine-generation equation (Ix et al., from
   US and European cohorts) does not transfer to these populations.

Exploratory, after the test: the same Bayes reader with no interventions in its world does as well on ARK (P30 74.3
with body size, 76.0 without; bias +0.6 and +0.3). As the single-visit synthetic analysis predicted, the gain on a
single visit comes from reading both clocks with a calibrated noise model, not from the interventions.

Over time (synthetic, 3,000 patients per kind, three seeds): the agent trained across interventions clears the gate
in all three seeds (worst 2.4 points behind the doctor told the break: diet in seeds 0 and 1, injury in seed 2); the agent trained without clock breaks
fails it in all three (diet, 5.1 to 5.6 points). Figure: docs/kidney_time.png.

## Sensitivity sweep (13 Dec, about 23:00): not pre-registered, one seed per world

Each world changes one of our own modelling choices (recalibrating where needed) and retrains all three agents.
Gate column: worst gap on progression calls behind the doctor told the break (the gate is 3 points).
Diet columns: CKD-EPI creatinine / trained without clock breaks / trained across interventions.

| World | across | without | diet false alarms (%) | diet stage right (%) |
|---|---|---|---|---|
| visits not aimed at the events | 0.8 | 3.5 | 10.1 / 4.4 / 1.6 | 57.0 / 70.7 / 75.9 |
| narrower diet range (0.8 to 1.25) | 0.5 | 1.3 | 7.4 / 2.5 / 1.5 | 64.2 / 76.6 / 77.8 |
| wider diet range (0.5 to 2.0) | 4.5 | 13.2 | 18.4 / 14.2 / 3.1 | 50.6 / 62.8 / 75.0 |
| larger secretion share (20 to 30 %), recalibrated | 2.1 | 5.6 | 11.9 / 6.4 / 2.9 | 56.3 / 69.8 / 75.8 |
| visit-to-visit noise x1.5 | 2.6 | 5.3 | 16.0 / 6.3 / 3.5 | 56.5 / 71.4 / 76.8 |

What the sweep supports: in every world the agent trained across interventions is closer to the doctor told the
break, right more often on diet patients, and raises fewer false alarms on them. The advantage grows with the size of
the break: small breaks look like noise and both agents pass; for the widest diet range even the agent trained
across interventions misses the gate. What it does not support: pass or fail verdicts for single worlds near the
3-point line (noise x1.5 at 2.6; the no-breaks agent with untargeted visits at 3.5), since one seed moves the worst
gap by about half a point in the main result. Data: results_kidney_sweep.json.
