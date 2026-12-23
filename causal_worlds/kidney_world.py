"""
Kidney stage as a hidden time: one clinic visit, simulated from published physiology.

In plain words
--------------
The kidney's true filtering rate, GFR, is hidden. It sets the disease stage (KDIGO G1 to G5). A clinician never sees GFR;
they see two blood markers, creatinine and cystatin C, which act like two clocks reading the hidden stage. Each marker
can be "broken" by something that has nothing to do with the kidney: a drug (trimethoprim), a diet, or steroids. This
module builds that world, the equations clinicians use today (CKD-EPI), and an ideal Bayes reader that knows the world.

The world (one visit)
---------------------
  creatinine (mg/dL) = K * CER * g / (14.4 * GFR * BSA / 1.73 * (1 + s * (1 - f))) * exp(e_cr)
      Mass balance at steady state: what the muscles make (generation), divided by what the kidney removes
      (filtration plus tubular secretion).
      CER (mg/day): Ix et al. 2011, equation D, without race: 879.89 + 12.51 weight - 6.19 age - 379.42 female.
      s: the share of creatinine removed by secretion, ~ U(0.10, 0.20) (about 15 %: Medsafe 2019; Delanaye 2011).
      BSA: Haycock body surface area (the formula ARK uses). K: one scale, fixed so CKD-EPI 2021 is unbiased.
  cystatin C (mg/L) = the CKD-EPI 2012 cystatin equation inverted, times (1 + c), times exp(e_cys).

Interventions (the training family), each breaking one clock only:
  trimethoprim  blocks a share f ~ U(0.5, 1) of creatinine secretion (Delanaye 2011; Berglund 1975: ~25 % rise)
  diet          scales creatinine generation by g ~ log-uniform(0.6, 1.5) beyond what body size predicts
  steroids      raise cystatin C by c ~ U(0.10, 0.50) with GFR unchanged (Zhu 2019; Bokenkamp-type dose effect)
The noises e_cr, e_cys are set so that CKD-EPI 2021 has its published accuracy on normal patients
(P30 about 87 % for creatinine, 91 % for creatinine plus cystatin C; Inker et al. 2021, Table 3).

Reading order for a first pass: stage -> the CKD-EPI equations -> cer, bsa, mean_log_cr -> sample -> likelihood ->
posterior -> read -> calibrate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

# The Bayes readers work on a grid of possible GFR values, 4 to 170, evenly spaced in log (finer where GFR is low).
GRID = np.exp(np.linspace(np.log(4.0), np.log(170.0), 360))
KINDS = ("normal", "trimethoprim", "diet", "steroids")
# How common each kind of patient is in the training family (the robust reader's prior over kinds).
PRIOR = {"normal": 0.40, "trimethoprim": 0.15, "diet": 0.25, "steroids": 0.20}
STAGE_NAMES = ("G1", "G2", "G3a", "G3b", "G4", "G5")


@dataclass
class Params:
    """Every constant of the world in one place, so a sensitivity sweep can change one and keep the rest."""
    K: float = 1.0                  # creatinine scale, fixed by calibrate()
    sd_cr: float = 0.10             # residual log-SD of creatinine (non-GFR causes we do not model)
    sd_cys: float = 0.10            # residual log-SD of cystatin C
    s_lo: float = 0.10              # secreted share of creatinine clearance: U(s_lo, s_hi)
    s_hi: float = 0.20
    f_lo: float = 0.5               # trimethoprim: blocked share of secretion, U(f_lo, f_hi)
    f_hi: float = 1.0
    g_lo: float = 0.6               # diet: generation multiplier, log-uniform(g_lo, g_hi)
    g_hi: float = 1.5
    c_lo: float = 0.10              # steroids: rise in cystatin C, U(c_lo, c_hi)
    c_hi: float = 0.50


P = Params()                        # the default constants; calibrate() returns a fitted copy


def stage(gfr):
    """KDIGO G stage as an index: 0 = G1 (>= 90), 1 = G2, 2 = G3a, 3 = G3b, 4 = G4, 5 = G5 (< 15)."""
    # searchsorted counts how many cut-offs lie at or below gfr (0 for GFR < 15, 5 for GFR >= 90);
    # 5 minus that count turns it round so that a higher index means worse kidneys.
    return 5 - np.searchsorted([15.0, 30.0, 45.0, 60.0, 90.0], np.asarray(gfr), side="right")


# ------------------------------------------------------------------------------------- CKD-EPI (clinical baselines)
# What laboratories report today. Each equation has a knot (kappa for creatinine, 0.8 for cystatin C): below it one
# power applies, above it another, which is what the min(., 1) and max(., 1) pairs do.
def egfr_cr(scr, age, female):
    """CKD-EPI 2021 creatinine equation, no race (Inker et al. 2021)."""
    k = np.where(female, 0.7, 0.9)                     # the knot, kappa
    a = np.where(female, -0.241, -0.302)               # the power below the knot, alpha
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def egfr_crcys(scr, scys, age, female):
    """CKD-EPI 2021 creatinine-cystatin C equation, no race (Inker et al. 2021)."""
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.219, -0.144)
    r, q = scr / k, scys / 0.8
    return (135 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -0.544 * np.minimum(q, 1) ** -0.323
            * np.maximum(q, 1) ** -0.778 * 0.9961 ** age * np.where(female, 0.963, 1.0))


def egfr_cys(scys, age, female):
    """CKD-EPI 2012 cystatin C equation (as used in Inker et al. 2021)."""
    q = scys / 0.8
    return 133 * np.minimum(q, 1) ** -0.499 * np.maximum(q, 1) ** -1.328 * 0.9962 ** age * np.where(female, 0.932, 1.0)


def scys_typical(gfr, age, female):
    """The cystatin C that the 2012 equation maps to this GFR (the equation solved backwards)."""
    base = 133 * 0.9962 ** age * np.where(female, 0.932, 1.0)       # the eGFR when q = 1, i.e. cystatin C = 0.8
    ratio = gfr / base                                               # = q ** power, so q = ratio ** (1 / power)
    # GFR at or below base means cystatin C above the knot (power -1.328); above base means below it (power -0.499).
    q = np.where(ratio <= 1.0, ratio ** (-1 / 1.328), ratio ** (-1 / 0.499))
    return 0.8 * q


# ------------------------------------------------------------------------------------------------ the mechanism
def cer(weight, age, female):
    """Creatinine excretion rate, mg/day: how much creatinine the muscles make (Ix et al. 2011, equation D, no race)."""
    return 879.89 + 12.51 * weight - 6.19 * age - 379.42 * female


def bsa(weight, height):
    """Haycock body surface area, m2 (weight in kg, height in cm)."""
    return 0.024265 * weight ** 0.5378 * height ** 0.3964


def mean_log_cr(gfr, cov, s, f, g, p: Params = P):
    """log creatinine before residual noise: log(generation / clearance). gfr broadcasts against s, f, g."""
    gen = cer(cov["weight"], cov["age"], cov["female"])
    # Clearance in dL/day: GFR is per 1.73 m2, so rescale to this body's size; 14.4 converts mL/min to dL/day.
    # (1 + s * (1 - f)) adds secretion: a share s of extra clearance, minus the part f that trimethoprim blocks.
    clear = 14.4 * gfr * bsa(cov["weight"], cov["height"]) / 1.73 * (1 + s * (1 - f))
    return np.log(p.K * gen * g / clear)


def mean_log_cys(gfr, cov, c):
    """log cystatin C before residual noise: the typical value for this GFR, raised by a share c (steroids)."""
    return np.log(scys_typical(gfr, cov["age"], cov["female"]) * (1 + c))


def sample_covariates(n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Sex, age (years), height (cm) and weight (kg) for n adults."""
    female = rng.random(n) < 0.5
    age = rng.uniform(20, 80, n)
    height = np.where(female, rng.normal(162, 7, n), rng.normal(175, 7, n))
    weight = np.clip(np.where(female, rng.normal(68, 14, n), rng.normal(78, 14, n)), 38, 140)
    return dict(female=female, age=age, height=height, weight=weight)


def sample(n: int, kind: str, rng: np.random.Generator, p: Params = P) -> Dict[str, np.ndarray]:
    """n single-visit patients, all of one kind. Returns covariates, the hidden gfr and the two readings."""
    cov = sample_covariates(n, rng)
    gfr = np.exp(rng.uniform(np.log(8), np.log(130), n))            # hidden truth: log-uniform from G5 to G1
    s = rng.uniform(p.s_lo, p.s_hi, n)
    # Each intervention draws its own magnitude; the other two stay at their "no effect" values (0, 1, 0).
    f = rng.uniform(p.f_lo, p.f_hi, n) if kind == "trimethoprim" else np.zeros(n)
    g = np.exp(rng.uniform(np.log(p.g_lo), np.log(p.g_hi), n)) if kind == "diet" else np.ones(n)
    c = rng.uniform(p.c_lo, p.c_hi, n) if kind == "steroids" else np.zeros(n)
    scr = np.exp(mean_log_cr(gfr, cov, s, f, g, p) + rng.normal(0, p.sd_cr, n))
    scys = np.exp(mean_log_cys(gfr, cov, c) + rng.normal(0, p.sd_cys, n))
    return dict(cov, gfr=gfr, scr=scr, scys=scys, kind=np.array([kind] * n))


def sample_mixture(n: int, rng: np.random.Generator, prior: Optional[Dict[str, float]] = None, p: Params = P):
    """n patients of mixed kinds, drawn in the proportions of prior, shuffled."""
    prior = prior or PRIOR
    counts = rng.multinomial(n, [prior[k] for k in KINDS])
    parts = [sample(m, k, rng, p) for k, m in zip(KINDS, counts) if m]
    out = {key: np.concatenate([q[key] for q in parts]) for key in parts[0]}
    perm = rng.permutation(n)
    return {key: v[perm] for key, v in out.items()}


# ------------------------------------------------------------------------------------------------ Bayes readers
# The ideal reader: for every GFR on the grid, how likely are this patient's two readings? Unknown magnitudes
# (s, and f, g or c) are averaged out over a small grid of their own (a quadrature).
_Q = (np.arange(16) + 0.5) / 16                                      # 16 midpoints of [0, 1]


def _magnitudes(kind: str, p: Params = P):
    """(M,) arrays s, f, g, c covering the kind's unknown magnitudes: 4 values of s times 16 of the kind's own."""
    s = p.s_lo + (p.s_hi - p.s_lo) * np.array([0.125, 0.375, 0.625, 0.875])
    if kind == "trimethoprim":
        m = p.f_lo + (p.f_hi - p.f_lo) * _Q
        S, F = np.meshgrid(s, m)                                     # every (s, f) pair; ravel() lists them
        return S.ravel(), F.ravel(), np.ones(S.size), np.zeros(S.size)
    if kind == "diet":
        m = np.exp(np.log(p.g_lo) + (np.log(p.g_hi) - np.log(p.g_lo)) * _Q)
        S, G = np.meshgrid(s, m)
        return S.ravel(), np.zeros(S.size), G.ravel(), np.zeros(S.size)
    if kind == "steroids":
        m = p.c_lo + (p.c_hi - p.c_lo) * _Q
        S, C = np.meshgrid(s, m)
        return S.ravel(), np.zeros(S.size), np.ones(S.size), C.ravel()
    return s, np.zeros(s.size), np.ones(s.size), np.zeros(s.size)    # normal: only s is unknown


def likelihood(x: Dict[str, np.ndarray], kind: str, p: Params = P, use_weight: bool = True) -> np.ndarray:
    """(n, G) likelihood of each patient's two readings at every grid GFR, under one kind, magnitudes averaged out.
    use_weight=False: the reader does not know weight and height and assumes the population's typical ones."""
    n = len(x["scr"])
    # Shapes: axis 0 = patients (n), axis 1 = grid GFR (G), axis 2 = magnitudes (M). Broadcasting fills the rest.
    cov = {k: x[k][:, None, None] for k in ("female", "age", "height", "weight")}
    if not use_weight:
        fem = x["female"][:, None, None]
        cov["weight"] = np.where(fem, 68.0, 78.0) + 0 * cov["weight"]  # "+ 0 * ..." keeps the (n, 1, 1) shape
        cov["height"] = np.where(fem, 162.0, 175.0) + 0 * cov["height"]
    s, f, g, c = (a[None, None, :] for a in _magnitudes(kind, p))
    G = GRID[None, :, None]
    mu_cr = mean_log_cr(G, cov, s, f, g, p)                          # expected log readings, (n, G, M)
    mu_cy = mean_log_cys(G, cov, c)
    lcr = np.log(x["scr"])[:, None, None]                            # observed log readings, (n, 1, 1)
    lcy = np.log(x["scys"])[:, None, None]
    # Gaussian log-likelihood of both readings (constants dropped; they cancel when the posterior is normalised)
    ll = -0.5 * ((lcr - mu_cr) / p.sd_cr) ** 2 - 0.5 * ((lcy - mu_cy) / p.sd_cys) ** 2
    return np.exp(ll).mean(axis=2) + 1e-300                          # average over magnitudes; 1e-300 avoids 0/0


def posterior(x, kinds, weights=None, p: Params = P, use_weight: bool = True, chunk: int = 200) -> np.ndarray:
    """(n, G) posterior over the grid under a mixture of kinds.
    kinds=[k] is the reader told the intervention; kinds=KINDS with weights=PRIOR is the robust reader."""
    weights = weights or {k: 1.0 for k in kinds}
    n = len(x["scr"])
    if n > chunk:                                                    # 200 patients at a time keeps memory small
        return np.concatenate([posterior({k: v[i:i + chunk] for k, v in x.items()}, kinds, weights, p, use_weight,
                                         chunk) for i in range(0, n, chunk)])
    lik = sum(weights[k] * likelihood(x, k, p, use_weight) for k in kinds)
    # Prior on GFR: flat in log GFR between 8 and 130 (as sample() draws it); the grid is already log-spaced.
    prior = ((GRID >= 8) & (GRID <= 130)).astype(float) + 1e-6
    post = lik * prior[None, :]
    return post / post.sum(1, keepdims=True)


def read(post: np.ndarray) -> Dict[str, np.ndarray]:
    """Decisions from a posterior: the most probable stage, whether P(GFR < 60) > 0.5, and the posterior median."""
    st = stage(GRID)
    stage_p = np.stack([post[:, st == k].sum(1) for k in range(6)], 1)   # probability of each stage
    cdf = post.cumsum(1)
    median = GRID[np.minimum((cdf < 0.5).sum(1), len(GRID) - 1)]          # first grid point where the cdf reaches 0.5
    return dict(stage=stage_p.argmax(1), below60=post[:, GRID < 60].sum(1) > 0.5, gfr=median)


def scores(x, est_stage, est_below60, est_gfr) -> Dict[str, float]:
    """Accuracy against the hidden truth: stage right (%), below-60 call right (%), P30 (%), median bias (mL/min)."""
    true = x["gfr"]
    return dict(stage=100 * float(np.mean(est_stage == stage(true))),
                below60=100 * float(np.mean(est_below60 == (true < 60))),
                p30=100 * float(np.mean(np.abs(est_gfr - true) <= 0.3 * true)),   # within 30 % of the truth
                bias=float(np.median(est_gfr - true)))


def equation_scores(x) -> Dict[str, Dict[str, float]]:
    """scores() for the three CKD-EPI equations."""
    out = {}
    for name, e in (("CKD-EPI creatinine", egfr_cr(x["scr"], x["age"], x["female"])),
                    ("CKD-EPI creatinine + cystatin C", egfr_crcys(x["scr"], x["scys"], x["age"], x["female"])),
                    ("CKD-EPI cystatin C", egfr_cys(x["scys"], x["age"], x["female"]))):
        out[name] = scores(x, stage(e), e < 60, e)
    return out


def calibrate(rng: np.random.Generator, n: int = 20000, target_cr: float = 87.0, target_crcys: float = 90.7,
              p: Params = P) -> Params:
    """Fix K so CKD-EPI creatinine is unbiased on normal patients, then the two residual SDs so the two CKD-EPI
    equations have their published P30 (Inker et al. 2021, Table 3) on normal patients. A plain grid search.
    (rng is not used: every candidate is scored on the same patients, seed 1, so the comparison is fair.)"""
    best = None
    for sd_cr in np.arange(0.04, 0.26, 0.01):
        for sd_cys in np.arange(0.04, 0.26, 0.01):
            q = Params(**{**p.__dict__, "sd_cr": sd_cr, "sd_cys": sd_cys, "K": 1.0})
            x = sample(n, "normal", np.random.default_rng(1), q)
            # Above the knot eGFR is proportional to creatinine ** -1.2, so multiplying creatinine by K multiplies
            # eGFR by K ** -1.2. To cancel a median log-bias b, take K = exp(b / 1.2).
            q.K = float(np.exp(np.median(np.log(egfr_cr(x["scr"], x["age"], x["female"]) / x["gfr"])) / 1.2))
            x = sample(n, "normal", np.random.default_rng(1), q)
            sc = equation_scores(x)
            err = (sc["CKD-EPI creatinine"]["p30"] - target_cr) ** 2 + \
                  (sc["CKD-EPI creatinine + cystatin C"]["p30"] - target_crcys) ** 2
            if best is None or err < best[0]:
                best = (err, q, sc)
    return best[1]
