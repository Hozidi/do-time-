"""
Kidney stage over chronological time: the single-visit world of kidney_world.py, followed for 18 months.

In plain words
--------------
Each patient has a hidden GFR that changes over 540 days. At eight visits a clinician sees the blood markers and must
say the stage, and whether the kidney is getting worse ("progression"). Some patients really get worse (an injury:
a changed time). Others only have a marker pushed off by a drug, steroids or a diet (a broken clock). A good reader
calls the first and ignores the second. Three small neural agents are trained here and compared with CKD-EPI.

The hidden trajectory
---------------------
A steady exponential decline (KDIGO: rapid progression is a sustained fall above 5 mL/min/1.73 m2 a year), and, for
the "injury" kind, an acute fall of 25 to 50 % that partly recovers with a time constant of two to eight weeks.
The stage changes only when this trajectory does.

The clocks at each visit
------------------------
Creatinine always; cystatin C at 60 % of visits (it is not ordered every time). A person's non-GFR factors stay the
same across visits (the between-person part of the calibrated single-visit noise); on top, each visit has its own
within-person biological plus analytical noise: about 6 % for creatinine (CVI 5.0 %, Thoni et al. 2022, plus
analytical) and about 4.7 % for cystatin C (CVI 3.2 %, CVA 3.5 %, cclm-2021-0543).

Kinds of patient (one each):
  normal        decline only
  injury        decline plus an acute injury: the kidney really changes (a changed time)
  trimethoprim  a course of 7 to 28 days blocking a share f of creatinine secretion: creatinine only (a broken clock)
  steroids      a course of 14 to 90 days raising cystatin C by c: cystatin C only (a broken clock)
  diet          from some day on, creatinine generation scaled by g: creatinine only, persistent (a broken clock)
Eight visits: six spread over the 540 days and two inside the event's window when there is one (blood is drawn when
something happens).

Reading order for a first pass: sample -> features -> progression_flags -> evaluate -> build_agent -> train_agent.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from . import kidney_world as KW

T_END = 540.0                # days of follow-up
N_VIS = 8                    # visits per patient
KINDS = ("normal", "injury", "trimethoprim", "steroids", "diet")
PRIOR = {"normal": 0.30, "injury": 0.20, "trimethoprim": 0.15, "steroids": 0.15, "diet": 0.20}
BREAKS = ("trimethoprim", "steroids", "diet")              # the kinds that break a clock (not the kidney)
SD_CR_WITHIN, SD_CYS_WITHIN = 0.06, 0.047                  # visit-to-visit log-SD of each marker
P_CYS = 0.6                  # share of visits where cystatin C is measured
TARGETED = True              # two of the eight visits fall inside the event's window (False: all visits spread)


def sample(n: int, kind: str, rng: np.random.Generator, p: KW.Params = KW.P) -> Dict[str, np.ndarray]:
    """n patients of one kind, each with N_VIS visits. Arrays of shape (n, N_VIS) for anything that changes by visit."""
    cov = KW.sample_covariates(n, rng)
    # Split the calibrated single-visit noise into a stable per-person part (b) and a per-visit part (WITHIN):
    # total variance = between + within, so between = total - within.
    sd_cr_b = np.sqrt(max(p.sd_cr ** 2 - SD_CR_WITHIN ** 2, 1e-6))
    sd_cy_b = np.sqrt(max(p.sd_cys ** 2 - SD_CYS_WITHIN ** 2, 1e-6))
    g0 = np.exp(rng.uniform(np.log(15), np.log(110), n))                                   # GFR on day 0
    # 70 % decline slowly (0 to 3 mL/min a year), 30 % fast (3 to 10): mL/min/1.73 m2 a year
    rate = np.where(rng.random(n) < 0.7, rng.uniform(0, 3, n), rng.uniform(3, 10, n))
    lam = rate / g0                  # exponential rate with the same initial slope
    s = rng.uniform(p.s_lo, p.s_hi, n)
    b_cr, b_cy = rng.normal(0, sd_cr_b, n), rng.normal(0, sd_cy_b, n)                     # stable per-person offsets
    # event window: it starts on day t_ev and lasts dur days (diet lasts to the end; normal has no event)
    t_ev = rng.uniform(60, T_END - 60, n)
    dur = {"trimethoprim": rng.uniform(7, 28, n), "steroids": rng.uniform(14, 90, n), "injury": rng.uniform(14, 56, n),
           "diet": np.full(n, T_END), "normal": np.zeros(n)}[kind]
    # visit times: six spread, two inside the window when there is an event
    base = np.sort(rng.uniform(0, T_END, (n, N_VIS)), 1)
    if kind != "normal" and TARGETED:
        # two visits between 15 % and 85 % of the way through the window (capped at 120 days for the diet)
        inside = t_ev[:, None] + rng.uniform(0.15, 0.85, (n, 2)) * np.minimum(dur, 120)[:, None]
        base[:, -2:] = inside        # replace the last two random visits, then sort the visits again
        base = np.sort(base, 1)
    t = base
    years = t / 365.0
    gfr = g0[:, None] * np.exp(-lam[:, None] * years)       # the steady decline, (n, N_VIS)
    f = np.zeros_like(t); g = np.ones_like(t); c = np.zeros_like(t)    # no clock broken by default
    after = t >= t_ev[:, None]                               # visits on or after the event starts
    if kind == "injury":
        d = rng.uniform(0.25, 0.5, n)[:, None]                    # size of the acute fall (25 to 50 %)
        keep = rng.uniform(0.0, 0.5, n)[:, None]                  # share of the fall that is never recovered
        tau = dur[:, None]                                        # recovery time constant
        # the fall decays from d towards d * keep: part of the injury heals, part stays
        drop = d * (keep + (1 - keep) * np.exp(-(t - t_ev[:, None]) / tau))
        gfr = gfr * np.where(after, 1 - drop, 1.0)
    active = after & (t <= (t_ev + dur)[:, None])            # visits inside the event's window
    if kind == "trimethoprim":
        f = np.where(active, rng.uniform(p.f_lo, p.f_hi, n)[:, None], 0.0)
    if kind == "steroids":
        c = np.where(active, rng.uniform(p.c_lo, p.c_hi, n)[:, None], 0.0)
    if kind == "diet":
        g = np.where(after, np.exp(rng.uniform(np.log(p.g_lo), np.log(p.g_hi), n))[:, None], 1.0)
        active = after
    covb = {k: v[:, None] for k, v in cov.items()}          # covariates as (n, 1) so they broadcast over visits
    # each reading = the mechanism + the person's stable offset + this visit's noise
    lcr = KW.mean_log_cr(gfr, covb, s[:, None], f, g, p) + b_cr[:, None] + rng.normal(0, SD_CR_WITHIN, t.shape)
    lcy = KW.mean_log_cys(gfr, covb, c) + b_cy[:, None] + rng.normal(0, SD_CYS_WITHIN, t.shape)
    has_cys = rng.random(t.shape) < P_CYS                     # cystatin C is NaN where it was not measured
    return dict(cov, t=t, gfr=gfr, scr=np.exp(lcr), scys=np.where(has_cys, np.exp(lcy), np.nan), active=active,
                kind=np.array([kind] * n), t_event=t_ev, event_days=dur)


def sample_mixture(n, rng, kinds=KINDS, prior=None, p: KW.Params = KW.P):
    """n patients of the given kinds, in the proportions of prior (renormalised over those kinds), shuffled."""
    prior = prior or {k: PRIOR[k] for k in kinds}
    w = np.array([prior[k] for k in kinds]); w = w / w.sum()
    counts = rng.multinomial(n, w)
    parts = [sample(m, k, rng, p) for k, m in zip(kinds, counts) if m]
    out = {key: np.concatenate([q[key] for q in parts]) for key in parts[0]}
    perm = rng.permutation(n)
    return {key: v[perm] for key, v in out.items()}


def features(x, aware: bool = False) -> np.ndarray:
    """(n, V, F) per-visit inputs: log readings (cystatin 0 with a mask when not measured), time, gap, covariates;
    aware adds which kind of intervention is active at the visit (the reader who knows the intervention)."""
    n, V = x["t"].shape
    lcy = np.log(x["scys"])
    m = ~np.isnan(lcy)                                                     # True where cystatin C was measured
    gap = np.diff(x["t"], axis=1, prepend=x["t"][:, :1]) / 365.0           # years since the previous visit (0 at first)
    # covariates are the same at every visit, so np.repeat copies them along the visit axis; /80, /170 rescale
    cols = [np.log(x["scr"]), np.where(m, lcy, 0.0), m.astype(float), x["t"] / 365.0, gap,
            np.repeat(x["age"][:, None] / 80.0, V, 1), np.repeat(x["female"][:, None].astype(float), V, 1),
            np.repeat(x["weight"][:, None] / 80.0, V, 1), np.repeat(x["height"][:, None] / 170.0, V, 1)]
    if aware:
        for k in BREAKS:                 # one 0/1 column per broken clock: "this clock is broken at this visit"
            cols.append(((x["kind"] == k)[:, None] & x["active"]).astype(float))
    return np.stack(cols, -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------- decisions
def stage(g):
    return KW.stage(g)


def progression_flags(g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(n, V) bool: at each visit, the value is >= 25 % below the highest value of the past 365 days AND its stage is
    worse than that highest value's stage (KDIGO 2012, computable form). Works on true or estimated GFR alike."""
    n, V = g.shape
    out = np.zeros((n, V), bool)
    for v in range(1, V):                                        # the first visit has no past, so never flagged
        win = (t[:, :v] >= (t[:, v:v + 1] - 365.0))              # earlier visits within the past year
        prev = np.where(win, g[:, :v], -np.inf)                  # -inf hides visits outside the year from max()
        best = prev.max(1)
        has = np.isfinite(best)                                  # False if no earlier visit in the year
        out[:, v] = has & (g[:, v] <= 0.75 * best) & (KW.stage(g[:, v]) > KW.stage(np.where(has, best, g[:, v])))
    return out


def lab_egfr(x) -> Dict[str, np.ndarray]:
    """What the laboratory reports: CKD-EPI 2021 creatinine at every visit, and creatinine-cystatin C where cystatin C
    was measured (creatinine otherwise)."""
    age = x["age"][:, None]; fem = x["female"][:, None]
    cr = KW.egfr_cr(x["scr"], age, fem)
    # nan_to_num puts a harmless 1.0 where cystatin C is missing; np.where then uses cr there anyway
    crcys = np.where(np.isnan(x["scys"]), cr, KW.egfr_crcys(x["scr"], np.nan_to_num(x["scys"], nan=1.0), age, fem))
    return {"CKD-EPI creatinine": cr, "CKD-EPI with cystatin C when measured": crcys}


def evaluate(x, est: np.ndarray) -> Dict[str, float]:
    """Scores of a GFR series est (n, V) against the truth: progression calls (all visits after the first), false
    alarms among visits whose kidney did not truly progress, stage accuracy, P30."""
    true_flag = progression_flags(x["gfr"], x["t"])[:, 1:]       # drop the first visit: it can never be flagged
    flag = progression_flags(est, x["t"])[:, 1:]
    tg, eg = x["gfr"], est
    neg = ~true_flag
    return dict(progression_acc=100 * float(np.mean(flag == true_flag)),
                false_alarm=100 * float(np.mean(flag[neg])) if neg.any() else float("nan"),
                missed=100 * float(np.mean(~flag[true_flag])) if true_flag.any() else float("nan"),
                stage=100 * float(np.mean(KW.stage(eg) == KW.stage(tg))),
                p30=100 * float(np.mean(np.abs(eg - tg) <= 0.3 * tg)))


# --------------------------------------------------------------------------------------------- the sequence agent
def build_agent(n_in: int, hidden: int = 96):
    """A small recurrent network. torch is imported here so the rest of the module runs without it."""
    import torch.nn as nn

    class Agent(nn.Module):
        """Reads the visits in order (a one-directional GRU: each estimate uses only the visits so far) and
        outputs log GFR at every visit."""
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU())                 # embed each visit
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)           # carry memory forward
            self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))   # read log GFR

        def forward(self, z):                    # z: (batch, visits, features)
            h, _ = self.gru(self.inp(z))         # h: (batch, visits, hidden)
            return self.out(h).squeeze(-1)       # (batch, visits)
    return Agent()


def train_agent(kinds, aware: bool, n_patients: int, steps: int, rng_seed: int, p: KW.Params = KW.P,
                batch: int = 256, lr: float = 2e-3, log=print):
    """Trains on freshly drawn patients from the given kinds (the reference clock: true GFR at each visit, as equations
    are fitted to measured GFR), MSE on log GFR. Returns the model and its normaliser.
    The three agents differ only in kinds and aware:
      told the break      kinds=KINDS,               aware=True   (the reference the gate compares with)
      across interventions kinds=KINDS,              aware=False
      without clock breaks kinds=(normal, injury),   aware=False"""
    import torch
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    pool = sample_mixture(n_patients, rng, kinds, p=p)
    X = features(pool, aware); Y = np.log(pool["gfr"]).astype(np.float32)
    # standardise each feature (mean 0, SD 1) over all patients and visits; the 0/1 "aware" columns are left as they are
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    if aware:
        mu[-len(BREAKS):], sd[-len(BREAKS):] = 0.0, 1.0
    Xn = torch.tensor((X - mu) / sd); Yt = torch.tensor(Y)
    model = build_agent(X.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)   # warm up, then anneal
    for step in range(steps):
        idx = torch.randint(0, len(Xn), (batch,))                 # a random batch of patients from the pool
        loss = ((model(Xn[idx]) - Yt[idx]) ** 2).mean()           # squared error on log GFR, every visit
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (step + 1) % max(1, steps // 5) == 0:
            log(f"  step {step + 1}/{steps}  loss {loss.item():.4f}")
    model.eval()
    return model, (mu, sd)


def agent_estimate(model, norm, x, aware: bool) -> np.ndarray:
    """(n, V) GFR estimates of a trained agent for patients x (same features and normaliser as in training)."""
    import torch
    mu, sd = norm
    with torch.no_grad():
        return np.exp(model(torch.tensor((features(x, aware) - mu) / sd)).numpy())
