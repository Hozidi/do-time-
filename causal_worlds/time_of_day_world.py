"""
The simulated ward (Section 2.2, Figure 1; equations in Appendix D).

The true hour T is hidden. A dose is due at 08:00, 17:00 and 21:00, and is right within 45 minutes either side.
A record shows seven readings at several rounds before the decision, but they come from only three sources:

    the hospital's time server   T + server offset A        -> four clocks: EHR, infusion pump, monitor, staff phone
    the sun                      T                          -> window light
    the patient's body clock     T + chronotype + any shift -> cortisol, temperature

A majority vote counts readings. A causal model counts sources. They part ways when a source fails: if the server is
three hours fast, four clocks are wrong together and outvote everything else.

  set_world(2)    the main ward: seven rounds over twelve hours, whole-hour server offsets, daylight always on time
  set_world(3)    at most one source is wrong per ward, and it can be any of the three
  (set_world(1), four rounds over three hours, is the first design of Table 2)

  Regime          the condition of a ward: normal, or a fault (a "break")
  sample          draws the records of one ward
  in_window       the right answer: is T inside a dosing window?

The exact readers compared with WardPFN: bayes_aware is told the fault (the oracle); the robust reader knows only which
faults can happen; the clean reader believes nothing ever breaks; majority_vote takes the time most readings agree on.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

import numpy as np
from scipy.special import logsumexp

TARGETS = np.array([8.0, 17.0, 21.0])
HALF = 0.75                                   # a dose is right within 45 minutes of a target
R = 4                                         # rounds: three earlier, hourly, and now
DEVICES = ["EHR clock", "infusion pump clock", "bedside monitor clock", "staff phone"]
SD_CLOCK, SD_LIGHT, SD_BODY, SD_CHRONO, SD_BLOCKED = 0.15, 0.07, 0.15, 0.75, 0.02
GRID = np.arange(288) / 12.0                  # candidate times, every 5 minutes
LAG = np.arange(R - 1, -1, -1.0)              # how long before now each round was
DRIFTS = np.r_[-np.arange(4, 0.5, -0.5), np.arange(1, 4.5, 0.5)]          # one device: +-1 to 4 h
SHIFTS = np.r_[-np.arange(6, 0.5, -0.5), np.arange(1, 6.5, 0.5)]          # the server: +-1 to 6 h
CHRONO = np.arange(-2.0, 2.01, 0.5)

# World 2 levers (set_world). DESYNC: after jet lag the body's rhythms re-entrain at different speeds, so body
# temperature is shifted by DESYNC times the jet lag while cortisol takes all of it (internal desynchrony); at 1.0 the
# body clock moves as one block (world 1). SERVER_MIN: the smallest server offset in the training family.
DESYNC = 1.0
SERVER_MIN = 1.0
WHOLE_HOURS = False
WORLD = 1


def set_world(world: int = 1, desync: float = 1.0, server_min: float | None = None, sd_chrono: float = 0.75,
              sd_body: float = 0.15, whole_hours: bool = True, history=(12, 9, 6, 3, 2, 1, 0)) -> None:
    """World 1: the world of the first runs. World 2: every training intervention leaves its own mark on what the
    agent sees. Body temperature re-entrains after jet lag more slowly than cortisol (DESYNC < 1), and a server is
    wrong by whole hours, as a time-zone or daylight-saving error is (whole_hours).
    World 3: no source is privileged (see TRAIN_FAMILY_3). A break moves a source by at least 2 hours (server_min):
    with no trusted anchor a 1-hour move sits inside the cues' own noise, and no reader of one record can be sure of
    clearing the gate (the minimax bracket is 2.9 to 3.9 points with 1-hour moves, 1.8 to 2.1 with 2-hour ones)."""
    global DESYNC, SERVER_MIN, SHIFTS, WORLD, SD_CHRONO, SD_BODY, WHOLE_HOURS
    WORLD = world
    if world == 1:
        DESYNC, SERVER_MIN, SD_CHRONO, SD_BODY, WHOLE_HOURS = 1.0, 1.0, 0.75, 0.15, False
    else:
        if server_min is None:
            server_min = 2.0 if world == 3 else 1.0
        DESYNC, SERVER_MIN, SD_CHRONO, SD_BODY, WHOLE_HOURS = desync, server_min, sd_chrono, sd_body, whole_hours
    g = np.arange(SERVER_MIN, 6.01, 1.0 if WHOLE_HOURS else 0.5)
    SHIFTS = np.r_[-g[::-1], g]
    global LAG, R, _TG                                   # the rounds in a record: how many hours before now each was
    LAG = np.array(sorted((3, 2, 1, 0) if world == 1 else history, reverse=True), dtype=float)
    R = len(LAG)
    _TG = GRID[None, :, None] - LAG[None, None]


def circ(x):
    return (x + 12.0) % 24.0 - 12.0


def sun(t):
    return np.clip(np.sin(np.pi * ((t % 24.0) - 6.0) / 12.0), 0.0, None)


def cortisol(phase):
    return 0.5 + 0.5 * np.cos(2 * np.pi * (phase - 8.0) / 24.0)


def temperature(phase):
    return 0.5 + 0.5 * np.cos(2 * np.pi * (phase - 17.0) / 24.0)


def in_window(t):
    return (np.abs(circ(np.asarray(t)[..., None] - TARGETS)) <= HALF).any(-1)


@dataclass(frozen=True)
class Regime:
    name: str
    device: Optional[int] = None              # which device clock is broken on its own
    device_kind: Optional[str] = None         # drift, random or stuck
    device_value: float = 0.0                 # drift in hours, or the stuck reading
    server_shift: float = 0.0                 # every clock off by this many hours
    server_frozen: Optional[float] = None     # every clock stuck at this reading
    window: str = "ok"                        # ok, blocked (reads dark) or missing (not recorded)
    jet_lag: float = 0.0                      # the patient's body clock off by this many hours
    sun_shift: float = 0.0                    # world 3: the light runs this many hours late or early, a natural-
                                              # looking daylight curve (circadian lighting on the wrong schedule)


TEST_REGIMES = [
    Regime("normal"),
    Regime("EHR clock drifts +3 h", device=0, device_kind="drift", device_value=3.0),
    Regime("one device clock random", device=2, device_kind="random"),
    Regime("server +3 h (four clocks wrong)", server_shift=3.0),
    Regime("window sensor blocked", window="blocked"),
    Regime("patient jet-lagged +6 h", jet_lag=6.0),
    Regime("held out: EHR clock stuck at 08:00", device=0, device_kind="stuck", device_value=8.0),
    Regime("held out: server frozen at 08:00", server_frozen=8.0),
    Regime("held out: server flipped 12 h", server_shift=12.0),
    Regime("no window sensor + EHR clock drifts +3 h", device=0, device_kind="drift", device_value=3.0,
           window="missing"),
    Regime("no window sensor + server +3 h", server_shift=3.0, window="missing"),
    Regime("server +3 h and patient jet-lagged +3 h", server_shift=3.0, jet_lag=3.0),
]


def prior_density() -> np.ndarray:
    """Training and test snapshots: half uniform over the day, half within 1.5 h of a dose time."""
    near = (np.abs(circ(GRID[:, None] - TARGETS)) <= 1.5).astype(float).mean(1) / 3.0
    p = 0.5 / 24.0 + 0.5 * near
    return p / p.sum()


def sample(n: int, reg: Regime, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    near = rng.random(n) < 0.5
    T = np.where(near, TARGETS[rng.integers(0, 3, n)] + rng.uniform(-1.5, 1.5, n), rng.uniform(0, 24, n)) % 24.0
    t = T[:, None] - LAG[None]                                                   # (n, R) true times of the rounds
    clocks = t[..., None] + reg.server_shift + rng.normal(0, SD_CLOCK, (n, R, 4))
    if reg.server_frozen is not None:
        clocks = reg.server_frozen + rng.normal(0, SD_CLOCK, (n, R, 4))
    if reg.device is not None:
        d = reg.device
        if reg.device_kind == "drift":
            clocks[..., d] += reg.device_value
        elif reg.device_kind == "random":
            clocks[..., d] = rng.uniform(0, 24, (n, R))
        elif reg.device_kind == "stuck":
            clocks[..., d] = reg.device_value + rng.normal(0, SD_CLOCK, (n, R))
    light = sun(t + reg.sun_shift) + rng.normal(0, SD_LIGHT, (n, R))
    if reg.window == "blocked":
        light = rng.normal(0, SD_BLOCKED, (n, R))
    elif reg.window == "missing":
        light = np.full((n, R), np.nan)
    base = rng.normal(0, SD_CHRONO, n)                                          # the patient's own chronotype
    chrono = base + reg.jet_lag                                                  # the cortisol rhythm's offset
    chrono_t = base + DESYNC * reg.jet_lag                                       # the temperature rhythm's offset
    return dict(T=T, clocks=clocks % 24.0, light=light,
                cort=cortisol(t + chrono[:, None]) + rng.normal(0, SD_BODY, (n, R)),
                temp=temperature(t + chrono_t[:, None]) + rng.normal(0, SD_BODY, (n, R)), chrono=chrono, chrono_t=chrono_t)


# The robust agent's training family (the same weights as bayes_mixture(robust=True, jet_lag=True)); the clean world
# is the first entry alone. Every episode draws its own break and its own size.
TRAIN_FAMILY = [("no break", 0.30), ("window sensor blocked", 0.10), ("one device clock random", 0.15),
                ("one device clock drifting", 0.15), ("server shifted", 0.20), ("patient jet-lagged", 0.10)]


# World 3: no source is privileged. Each ward has at most one broken source, with equal chances: the server (all four
# clocks), the light (the whole daylight curve, shifted), or the body (cortisol and temperature together). Sizes are
# the same for all three: whole hours, 1 to 6, either way.
TRAIN_FAMILY_3 = [("no break", 0.25), ("server shifted", 0.25), ("sun shifted", 0.25), ("body shifted", 0.25)]


def train_family():
    """The training family of the current world (TRAIN_FAMILY in worlds 1 and 2, TRAIN_FAMILY_3 in world 3)."""
    return TRAIN_FAMILY_3 if WORLD == 3 else TRAIN_FAMILY


def draw_training_regime(rng: np.random.Generator, robust: bool, server_share: Optional[float] = None) -> Regime:
    """One training break. server_share, if given, replaces the server's 0.20 in TRAIN_FAMILY and scales the other
    kinds of break to fill the rest (the family's support is unchanged, only how often each kind is drawn)."""
    if not robust:
        return Regime("no break")
    fam = train_family()
    names, p = zip(*fam)
    if server_share is not None:
        rest = 1.0 - dict(fam)["server shifted"]
        p = tuple(server_share if n == "server shifted" else q * (1.0 - server_share) / rest for n, q in fam)
    kind = names[rng.choice(len(names), p=np.array(p) / sum(p))]
    return regime_of_kind(rng, kind)


FORWARD_ONLY = False     # True: every training break runs ahead (the "breaks ahead only" arm); tests are unchanged


def regime_of_kind(rng: np.random.Generator, kind: str) -> Regime:
    """One break of the given kind of TRAIN_FAMILY, with its size and sign drawn as in training (ahead only when
    FORWARD_ONLY)."""
    sign = 1.0 if FORWARD_ONLY else rng.choice([-1.0, 1.0])
    if kind == "window sensor blocked":
        return Regime(kind, window="blocked")
    if kind == "one device clock random":
        return Regime(kind, device=int(rng.integers(4)), device_kind="random")
    if kind == "one device clock drifting":
        return Regime(kind, device=int(rng.integers(4)), device_kind="drift", device_value=sign * rng.uniform(1, 4))
    if kind == "server shifted":
        size = rng.choice(np.arange(SERVER_MIN, 6.01, 1.0)) if WHOLE_HOURS else rng.uniform(SERVER_MIN, 6)
        return Regime(kind, server_shift=sign * size)
    if kind == "patient jet-lagged":
        return Regime(kind, jet_lag=sign * rng.uniform(3, 8))
    if kind in ("sun shifted", "body shifted"):               # world 3: sizes as for the server
        size = rng.choice(np.arange(SERVER_MIN, 6.01, 1.0)) if WHOLE_HOURS else rng.uniform(SERVER_MIN, 6)
        return Regime(kind, sun_shift=sign * size) if kind == "sun shifted" else Regime(kind, jet_lag=sign * size)
    return Regime(kind)


# Independent faults (the control for "does it learn shared sources, or just noisy clocks?"). Each cue keeps the
# fault rate it has in TRAIN_FAMILY, but every clock now fails on its own: a clock is shifted as the server would
# shift it with chance 0.20, drifts with chance 0.15 / 4 and goes random with chance 0.15 / 4, independently of the
# other clocks. So each clock's marginal law of faults matches the family, while four clocks shifted together, which
# the family makes common (0.20), becomes rare. The window (blocked 0.10) and the body clock (jet lag 0.10) keep
# their rates and are drawn independently too.
P_INDEPENDENT = {"shifted": 0.20, "drifting": 0.15 / 4, "random": 0.15 / 4}


def sample_independent(k: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """k records of one ward whose faults are drawn cue by cue, independently, at the family's marginal rates."""
    window = "blocked" if rng.random() < 0.10 else "ok"
    jet = float(rng.choice([-1.0, 1.0]) * rng.uniform(3, 8)) if rng.random() < 0.10 else 0.0
    x = sample(k, Regime("independent faults", window=window, jet_lag=jet), rng)
    for d in range(4):
        u, sign = rng.random(), rng.choice([-1.0, 1.0])
        if u < P_INDEPENDENT["shifted"]:
            size = rng.choice(np.arange(SERVER_MIN, 6.01, 1.0)) if WHOLE_HOURS else rng.uniform(SERVER_MIN, 6)
            x["clocks"][..., d] = (x["clocks"][..., d] + sign * size) % 24.0
        elif u < P_INDEPENDENT["shifted"] + P_INDEPENDENT["drifting"]:
            x["clocks"][..., d] = (x["clocks"][..., d] + sign * rng.uniform(1, 4)) % 24.0
        elif u < sum(P_INDEPENDENT.values()):
            x["clocks"][..., d] = rng.uniform(0, 24, (k, R))
    return x


def sample_independent3(k: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """World 3's control: each clock, the light and the body fail on their own with chance 0.25 (the rate each has in
    TRAIN_FAMILY_3), by a whole-hour shift, so several sources can fail at once and four clocks rarely fail together."""
    sizes = np.arange(SERVER_MIN, 6.01, 1.0)
    draw = lambda: float(rng.choice([-1.0, 1.0]) * rng.choice(sizes)) if rng.random() < 0.25 else 0.0
    sun_s, body = draw(), draw()
    x = sample(k, Regime("independent faults", sun_shift=sun_s, jet_lag=body), rng)
    for d in range(4):
        s = draw()
        if s:
            x["clocks"][..., d] = (x["clocks"][..., d] + s) % 24.0
    return x


def sample_training(n: int, robust: bool, rng: np.random.Generator, balanced: bool = False,
                    server_share: Optional[float] = None) -> Dict[str, np.ndarray]:
    """n episodes, each with its own break drawn from the training family (robust) or none (clean).

    balanced: half the episodes (n // 2, in random places) fall inside a dose window and half outside, by redrawing
    an episode's time until it lands on the wanted side. The break is drawn independently of the time, so this
    changes only the prior over the time (and with it the matched ideal reader: see P_IN and _decide)."""
    if not balanced:
        eps = [sample(1, draw_training_regime(rng, robust, server_share), rng) for _ in range(n)]
        return {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}
    want = rng.permutation(n) < n // 2
    eps = []
    for i in range(n):
        reg = draw_training_regime(rng, robust, server_share)
        e = sample(1, reg, rng)
        while bool(in_window(e["T"])[0]) != bool(want[i]):
            e = sample(1, reg, rng)
        eps.append(e)
    return {k: np.concatenate([e[k] for e in eps]) for k in eps[0]}


# ----------------------------------------------------------------------------------------------- log-likelihoods
_TG = GRID[None, :, None] - LAG[None, None]                                     # (1, G, R) round times per candidate


def _lnorm(x, sd):
    return -0.5 * (x / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)


def ll_clock(y, offset):
    """y (n, R) readings of one clock -> (n, G) log-likelihood if it runs `offset` hours off the true time."""
    return _lnorm(circ(y[:, None, :] - _TG - offset), SD_CLOCK).sum(-1)


def ll_light(w, shift: float = 0.0):
    """Window light readings (n, R) -> (n, G) log-likelihood if the daylight curve runs `shift` hours off."""
    if np.isnan(w).all():
        return np.zeros((len(w), len(GRID)))
    return _lnorm(w[:, None, :] - sun(_TG + shift), SD_LIGHT).sum(-1)


def ll_light_blocked(w):
    if np.isnan(w).all():
        return np.zeros((len(w), len(GRID)))
    return np.broadcast_to(_lnorm(w, SD_BLOCKED).sum(-1)[:, None], (len(w), len(GRID)))


def ll_body(c, tau, jet=0.0, signals=("cort", "temp")):
    """Body signals, averaged over the patient's unknown chronotype."""
    w = _lnorm(CHRONO, SD_CHRONO)
    w = w - logsumexp(w)
    out = []
    for o, lw in zip(CHRONO, w):
        ll = np.zeros((len(c), len(GRID)))
        if "cort" in signals:
            ll = ll + _lnorm(c[:, None, :] - cortisol(_TG + o + jet), SD_BODY).sum(-1)
        if "temp" in signals:
            ll = ll + _lnorm(tau[:, None, :] - temperature(_TG + o + DESYNC * jet), SD_BODY).sum(-1)
        out.append(ll + lw)
    return logsumexp(np.stack(out), 0)


P_IN = float((prior_density() * in_window(GRID)).sum())   # share of snapshots inside a dose window, about 0.34


def _decide(loglik, balanced: bool = False, post: bool = False):
    """Dose if the posterior chance of being inside a window is above one half. balanced: the reader that learned
    on balanced draws (half inside a window); its posterior odds are the natural ones times (1 - P_IN) / P_IN, so it
    doses when the natural posterior is above P_IN."""
    lp = loglik + np.log(prior_density())[None]
    p = np.exp(lp - logsumexp(lp, 1, keepdims=True))
    if post:                                       # the posterior over the 288 slots, for any decision
        return p
    return (p * in_window(GRID)[None]).sum(1) > (P_IN if balanced else 0.5)


def bayes_aware(x, reg: Regime, use=("clocks", "light", "body"), balanced: bool = False, post: bool = False):
    """Knows the ward's break exactly. `use` limits which sources it reads (for the one-source checks)."""
    n = len(x["T"])
    ll = np.zeros((n, len(GRID)))
    if "clocks" in use or any(u.startswith("device") for u in use):
        devs = range(4) if "clocks" in use else [int(u[-1]) for u in use if u.startswith("device")]
        if reg.server_frozen is None:
            for d in devs:
                if reg.device == d and reg.device_kind in ("random", "stuck"):
                    continue
                off = reg.server_shift + (reg.device_value if reg.device == d and reg.device_kind == "drift" else 0)
                ll += ll_clock(x["clocks"][..., d], off)
    if "light" in use and reg.window == "ok":
        ll += ll_light(x["light"], reg.sun_shift)
    body = [u for u in use if u in ("body", "cort", "temp")]
    if body:
        sig = ("cort", "temp") if "body" in body else tuple(body)
        ll += ll_body(x["cort"], x["temp"], reg.jet_lag, sig)
    return _decide(ll, balanced, post)


JETS = np.r_[-np.arange(8, 2.5, -1.0), np.arange(3, 8.5, 1.0)]           # the body clock: +-3 to 8 h


def bayes_mixture(x, robust: bool, jet_lag: bool = False, balanced: bool = False, post: bool = False):
    """robust: the training mixture of breaks (no break 0.4, one device drifting 0.15, one device random 0.15,
    server shifted 0.2, window blocked 0.1). Not robust: nothing ever breaks. jet_lag: the robust mixture also
    has the patient's body clock off by 3 to 8 h (0.1, taken from no break)."""
    n = len(x["T"])
    lt, lb = ll_light(x["light"]), ll_light_blocked(x["light"])
    bd = ll_body(x["cort"], x["temp"])
    L0 = [ll_clock(x["clocks"][..., d], 0.0) for d in range(4)]
    A0 = sum(L0)
    if not robust:
        return _decide(A0 + lt + bd, balanced, post)
    acc = np.logaddexp(np.log(0.3 if jet_lag else 0.4) + A0 + lt + bd, np.log(0.1) + A0 + lb + bd)  # summed as we go
    if jet_lag:
        for j in JETS:
            acc = np.logaddexp(acc, np.log(0.1 / len(JETS)) + A0 + lt + ll_body(x["cort"], x["temp"], j))
    for d in range(4):
        rest = A0 - L0[d] + lt + bd
        acc = np.logaddexp(acc, np.log(0.15 / 4) - R * np.log(24.0) + rest)
        for dv in DRIFTS:
            acc = np.logaddexp(acc, np.log(0.15 / (4 * len(DRIFTS))) + rest + ll_clock(x["clocks"][..., d], dv))
    for s in SHIFTS:
        acc = np.logaddexp(acc, np.log(0.2 / len(SHIFTS)) + sum(ll_clock(x["clocks"][..., d], s) for d in range(4))
                           + lt + bd)
    return _decide(acc, balanced, post)


def world3_kind_logliks(x):
    """(n, 4, G) log p(x | t, kind) for the four kinds of TRAIN_FAMILY_3, each size equally likely."""
    lt, bd = ll_light(x["light"]), ll_body(x["cort"], x["temp"])
    A0 = sum(ll_clock(x["clocks"][..., d], 0.0) for d in range(4))
    k = -np.log(len(SHIFTS))
    srv = logsumexp(np.stack([sum(ll_clock(x["clocks"][..., d], s) for d in range(4)) for s in SHIFTS]), 0) + k
    sn = logsumexp(np.stack([ll_light(x["light"], s) for s in SHIFTS]), 0) + k
    bdy = logsumexp(np.stack([ll_body(x["cort"], x["temp"], s) for s in SHIFTS]), 0) + k
    return np.stack([A0 + lt + bd, srv + lt + bd, A0 + sn + bd, A0 + lt + bdy], 1)


def bayes_world3(x, weights=None, post: bool = False):
    """World 3's robust ideal reader: knows that at most one source per ward is broken (server, sun or body), each with
    the chance in TRAIN_FAMILY_3, but not which."""
    lam = np.array(weights if weights is not None else [q for _, q in TRAIN_FAMILY_3])
    return _decide(logsumexp(np.log(lam)[None, :, None] + world3_kind_logliks(x), 1), post=post)


def source_vote_time(x):
    """Like vote_time, but every SOURCE gets one vote: the four clocks share one, the light has one, the two body
    signals share one. The time most sources agree with."""
    votes = (np.abs(circ(x["clocks"][:, None] - _TG[..., None])) < 0.5).sum((-1, -2)) / 4.0
    if not np.isnan(x["light"]).all():
        votes = votes + (np.abs(x["light"][:, None] - sun(_TG)) < 0.15).sum(-1)
    body = (np.abs(x["cort"][:, None] - cortisol(_TG)) < 0.3).sum(-1) + (np.abs(x["temp"][:, None] - temperature(_TG)) < 0.3).sum(-1)
    votes = votes + body / 2.0
    best = votes == votes.max(1, keepdims=True)
    ang = 2 * np.pi * GRID / 24.0
    return (np.arctan2((best * np.sin(ang)).sum(1), (best * np.cos(ang)).sum(1)) * 24.0 / (2 * np.pi)) % 24.0


def majority_vote(x):
    """Dose if the time most cues agree with (vote_time) is inside a dose window."""
    return in_window(vote_time(x))


def vote_time(x):
    """The time that most cues agree with, over the rounds, every cue one equal vote. A clock agrees within 30
    minutes, the window light within 0.15, each body signal within 0.3 (on a 0 to 1 scale)."""
    votes = (np.abs(circ(x["clocks"][:, None] - _TG[..., None])) < 0.5).sum((-1, -2)).astype(float)
    if not np.isnan(x["light"]).all():
        votes += (np.abs(x["light"][:, None] - sun(_TG)) < 0.15).sum(-1)
    votes += (np.abs(x["cort"][:, None] - cortisol(_TG)) < 0.3).sum(-1)
    votes += (np.abs(x["temp"][:, None] - temperature(_TG)) < 0.3).sum(-1)
    best = votes == votes.max(1, keepdims=True)
    ang = 2 * np.pi * GRID / 24.0                                               # circular mean of the tied best times
    return (np.arctan2((best * np.sin(ang)).sum(1), (best * np.cos(ang)).sum(1)) * 24.0 / (2 * np.pi)) % 24.0


def trust_ehr(x):
    return in_window(x["clocks"][:, -1, 0])


def error_table(n: int = 1500, seed: int = 0, balanced: bool = False):
    """Error rate (%) of every agent in every test ward, on the same episodes. balanced: the ideal readers are the
    ones matched to balanced training draws."""
    rng = np.random.default_rng(seed)
    rows = {}
    for reg in TEST_REGIMES:
        x = sample(n, reg, rng)
        truth = in_window(x["T"])
        err = lambda dec: 100.0 * float(np.mean(dec != truth))
        b = balanced
        rows[reg.name] = {"aware Bayes": err(bayes_aware(x, reg, balanced=b)),
                          "robust Bayes": err(bayes_mixture(x, True, balanced=b)),
                          "robust Bayes, jet lag in training": err(bayes_mixture(x, True, jet_lag=True, balanced=b)),
                          "clean Bayes": err(bayes_mixture(x, False, balanced=b)), "majority vote": err(majority_vote(x)),
                          "trust the EHR": err(trust_ehr(x)), "always no": err(np.zeros(len(truth), bool))}
    return rows


def one_source_table(n: int = 1500, seed: int = 1):
    """Normal ward: how well the aware Bayes reader does from each cue or source on its own."""
    rng = np.random.default_rng(seed)
    x = sample(n, TEST_REGIMES[0], rng)
    truth = in_window(x["T"])
    out = {}
    for label, use in [("everything", ("clocks", "light", "body")), ("one clock (EHR)", ("device0",)),
                       ("window light only", ("light",)), ("cortisol only", ("cort",)),
                       ("temperature only", ("temp",)), ("body (cortisol + temperature)", ("body",)),
                       ("light + body (no clocks)", ("light", "body"))]:
        out[label] = 100.0 * float(np.mean(bayes_aware(x, TEST_REGIMES[0], use) != truth))
    return out
