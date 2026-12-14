"""
Mixed time cues: the toy world of time_transfer, read the way a person reads time, by several kinds of cue at once.

Each event i of a sequence can be read by
    clock   y_i = t_i + sigma_i * eps                 when it happened (the clock coordinate); clocks break as before
    delay   u_i = d_i + rho_i * eps,  d_i = t_i - t_(i-1)   how long since the previous event (the delay
                                                      coordinate), like "I have been ill for three days"
    sun     cos, sin of 2 pi (t_i + eta * eps)        time of day: a clock that wraps every day (period 1)
A place has one record format, shared by all its sequences: which cue it keeps for which event. Arm "gaps" draws the
format at random (each cue kept with some probability); arm "full" keeps every cue. Everything else (unknown origin,
a random delay law per link, one broken clock in half the places) is the toy world of time_transfer, so the encoder
is still supervised on the true times and the clock-only encoders of time_transfer are the third arm.

In the hospital the clocks are k1, k2, k3 as before. A format can add the patient's own report of how long they have
been ill when the illness peaks (a delay cue for peak - onset) or lack the triage clock k2 altogether. The sun is a
training cue only: no hospital records it.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pfn_time import NMAX, SCALE, TimePFN, mdn_logp, mdn_place
from .time_transfer import SD, SHIFTS, sample_toy, toy_cfg

# ----------------------------------------------------------------------------------------------- the toy world


def cue_cfg(**kw) -> Dict:
    cfg = toy_cfg(rho=[0.05, 1.0], eta=[0.02, 0.2], keep_clock=0.75, keep_delay=0.5, keep_sun=0.5)
    cfg.update(kw)
    return cfg


def sample_cues(B: int, N: int, cfg: Dict, gen: torch.Generator, device, p_break: float, gaps: bool) -> Dict:
    """The toy world's batch plus a delay cue and a sun cue per event and each place's record format."""
    b = sample_toy(B, N, cfg, gen, device, p_break)
    t = b.pop("t_all")                                                   # (B, K1, N)
    K1 = t.shape[1]
    U = lambda *shape: torch.rand(*shape, generator=gen, device=device)
    Z = lambda *shape: torch.randn(*shape, generator=gen, device=device)
    lu = lambda shape, lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * U(*shape))
    d = torch.diff(F.pad(t, (1, 0)), dim=-1)
    rho = lu((B, N), *cfg["rho"])
    u = d + rho[:, None] * Z(B, K1, N)
    eta = lu((B, N), *cfg["eta"])
    ph = 2 * math.pi * (t + eta[:, None] * Z(B, K1, N))
    if gaps:
        pc, pu, ps = (U(B, N) < cfg["keep_clock"]).float(), (U(B, N) < cfg["keep_delay"]).float(), \
                     (U(B, N) < cfg["keep_sun"]).float()
    else:
        pc, pu, ps = (torch.ones(B, N, device=device) for _ in range(3))
    pu[:, 0] = 0.0                                                       # no delay cue for the first event
    pad = lambda x: F.pad(x, (0, NMAX - N))
    per_place = lambda p: pad(p)[:, None].expand(B, K1, NMAX)
    b.update(pc=per_place(pc), pu=per_place(pu), ps=per_place(ps), u=pad(u), cs=pad(torch.cos(ph)),
             sn=pad(torch.sin(ph)))
    return b


# ----------------------------------------------------------------------------------------------- the network


class CueTimePFN(TimePFN):
    """TimePFN whose sequences carry clock, delay and sun cues, each with a presence bit. A missing reading is zero,
    so a head's mixture mean (gate * reference + offset) falls back on its offset alone where the reference is
    missing. The joint head's reference is y_i - t_(i-1) where the clock reads, else the delay cue u_i."""

    NCH = 13

    def __init__(self, cfg: Dict):
        super().__init__(cfg)
        D, M = cfg["d_model"], cfg["M"]
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, 2 * D), nn.GELU(), nn.Linear(2 * D, 2 * D), nn.GELU(),
                                         nn.Linear(2 * D, o))
        self.enc = nn.Sequential(nn.Linear(self.NCH * NMAX, D), nn.GELU(), nn.Linear(D, D))
        self.clock = mlp(D + 8 * NMAX, NMAX * 4 * M)
        self.delay = mlp(D + 8 * NMAX, NMAX * 4 * M)
        self.joint = mlp(D + 7 * NMAX + 1, 4 * M)

    @staticmethod
    def _cues(b: Dict):
        mask = b["mask"]
        pc, pu, ps = b["pc"] * mask, b["pu"] * mask, b["ps"] * mask
        ys = b["y"] / SCALE * pc
        pair = pc * F.pad(pc[..., :-1], (1, 0), value=1.0)              # both ends of the gap are read (origin: 0)
        dy = torch.diff(F.pad(ys, (1, 0)), dim=-1) * pair
        us = b["u"] / SCALE * pu
        return pc, pu, ps, ys, pair, dy, us, b["cs"] * ps, b["sn"] * ps

    def represent_cues(self, b: Dict) -> torch.Tensor:
        pc, pu, ps, ys, pair, dy, us, cs, sn = self._cues(b)
        B, K1, _ = ys.shape
        lag = F.pad(dy[..., :-1] * dy[..., 1:], (0, 1))
        cons = (us - dy) * pu * pair                                     # what the delay cue says minus the clocks
        feat = torch.cat([ys, dy, dy ** 2, lag, pc, us, us ** 2, cons, pu, cs, sn, ps,
                          b["mask"].expand(B, K1, NMAX)], -1)
        x = self.enc(feat)
        x = x + F.pad(self.qtype[None, None], (0, 0, K1 - 1, 0))
        am = torch.zeros(K1, K1, dtype=torch.bool, device=ys.device)
        am[:-1, -1] = True
        return self.norm(self.backbone(x, mask=am)[:, -1])

    def _joint_cues(self, h, dprev, yq, pcq, uq, puq, mask):
        B, D = h.shape
        eye = torch.eye(NMAX, device=h.device)
        lower = torch.tril(torch.ones(NMAX, NMAX, device=h.device), -1)
        prev = dprev[:, None, :] * lower[None]
        tcur = prev.sum(-1, keepdim=True)                                # t_(i-1)
        rem = (yq[:, None, :] - tcur) * mask * pcq[:, None, :]           # [i, j] = y_j - t_(i-1) where clock j reads
        ex = lambda x: x[:, None].expand(B, NMAX, NMAX)
        feats = torch.cat([h[:, None].expand(B, NMAX, D), eye[None].expand(B, NMAX, NMAX), prev,
                           lower[None].expand(B, NMAX, NMAX) * mask, rem, ex(pcq), ex(uq), ex(puq), tcur], -1)
        ref = pcq * torch.diagonal(rem, dim1=-2, dim2=-1) + (1 - pcq) * puq * uq
        zero = torch.zeros_like(ref)
        return mdn_place(self.joint(feats), ref, zero, zero)

    def heads(self, b: Dict):
        mask = b["mask"]
        h = self.represent_cues(b)
        B = h.shape[0]
        t, d = b["t"] / SCALE, b["d"] / SCALE
        pc, pu, ps, ys, pair, dy, us, cs, sn = (x[:, -1] for x in self._cues(b))
        q = torch.cat([h, ys, dy, pc, us, pu, cs, sn, ps], -1)
        zero = torch.zeros_like(ys)
        pcl = mdn_place(self.clock(q).view(B, NMAX, -1), ys, zero, zero)
        pd = mdn_place(self.delay(q).view(B, NMAX, -1), torch.where(pair > 0, dy, us), zero, zero)
        pj = self._joint_cues(h, d * mask, ys, pc, us, pu, mask)
        nll = {k: -(mdn_logp(p, x) * mask).sum(-1) for k, p, x in (("clock", pcl, t), ("delay", pd, d),
                                                                     ("joint", pj, d))}
        return nll, dict(h=h, pc=pcl, pd=pd, yq=ys)


def train_cue_encoder(cfg: Dict, seed: int, gaps: bool, out_path: str, steps: int, p_break: float = 0.5,
                      log=print, ckpt_every: int = 500) -> CueTimePFN:
    """CPU training of a CueTimePFN; same schedule as time_transfer.train_encoder; resumes from out_path."""
    import os
    import time
    from .pfn_time import _save
    torch.manual_seed(seed)
    model = CueTimePFN(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    step = 0
    if os.path.exists(out_path):
        st = torch.load(out_path, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        log(f"resumed at step {step}")
    gen = torch.Generator()
    t0, run = time.time(), []
    model.train()
    while step < steps:
        rng = np.random.default_rng([seed, step])
        N = int(rng.choice(cfg["lengths"]))
        gen.manual_seed(seed * 1_000_003 + step)
        b = sample_cues(cfg["batch"], N, cfg, gen, "cpu", p_break, gaps)
        lr = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        nll, _ = model.heads(b)
        loss = (nll["clock"] + nll["delay"] + nll["joint"]).mean() / N
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        step += 1
        run.append(float(loss.detach()))
        if step % ckpt_every == 0 or step == steps:
            _save(out_path, dict(model=model.state_dict(), opt=opt.state_dict(), step=step))
            log(f"  step {step}/{steps}  loss {np.mean(run[-ckpt_every:]):.3f}  ({(time.time() - t0) / 60:.1f} min)")
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------- the hospital

SD_REPORT = 0.5                    # the patient's own "ill for X days" at the peak: a delay cue for peak - onset
FORMATS = {                        # which clocks the hospital keeps (k1, k2, k3) and whether it asks for the report
    "clocks": ((1, 1, 1), False),
    "clocks + report": ((1, 1, 1), True),
    "no triage clock": ((1, 0, 1), False),
    "no triage clock + report": ((1, 0, 1), True),
}
CUE_HOSPITALS = ([("clocks", s) for s in SHIFTS]
                 + [("clocks + report", s) for s in SHIFTS[:4]]
                 # added after seeing seed 0 (not pre-registered): the mirror image of s2 (peak clock late instead of
                 # triage clock late) tells a real fix from a habit of blaming the triage clock
                 + [("clocks + report", "s6_exposure_clock_broken"), ("clocks + report", "s7_peak_logged_2d_late")]
                 # added on 12 Dec, 20:0x, with the majority-vote baseline (not pre-registered): two of the three
                 # clocks broken at once, so most of the votes are wrong
                 + [("clocks", "s8_exposure_random_and_onset_as_peak"),
                    ("clocks + report", "s8_exposure_random_and_onset_as_peak")]
                 + [("no triage clock", "s0_normal"), ("no triage clock + report", "s0_normal")])


def _sample_full(n: int, shift: str, rng: np.random.Generator):
    """time_transfer.sample_hospital, also returning the true peak (same mechanisms, same order of draws; a test
    checks the two agree)."""
    inf = rng.normal(2.0 if shift == "s5_god_shifts_time" else 0.0, 1.0, n)
    onset = inf + rng.normal(5.0 if shift == "s4_longer_incubation" else 3.0, 0.7, n)
    peak = onset + rng.normal(4.0, 1.0, n)
    k1 = inf + rng.normal(0, SD["k1"], n)
    k2 = onset + rng.normal(0, SD["k2"], n)
    k3 = peak + rng.normal(0, SD["k3"], n)
    if shift == "s1_onset_clock_broken":
        k2 = 3.0 + rng.normal(0, 2.0, n) + rng.normal(0, 0.1, n)
    elif shift == "s2_onset_logged_2d_late":
        k2 = k2 + 2.0
    elif shift == "s3_onset_logged_as_peak":
        k2 = peak + rng.normal(0, SD["k2"], n)
    elif shift == "s6_exposure_clock_broken":
        k1 = rng.normal(0, 2.0, n)
    elif shift == "s7_peak_logged_2d_late":
        k3 = k3 + 2.0
    elif shift == "s8_exposure_random_and_onset_as_peak":
        k2 = peak + rng.normal(0, SD["k2"], n)
        k1 = rng.normal(0, 2.0, n)
    return np.stack([k1, k2, k3], 1), onset, peak


def sample_cue_hospital(n: int, fmt: str, shift: str, rng: np.random.Generator):
    """Records Y (n, 3) with absent clocks set to nan, the report R (n,) or nan, and the true onsets."""
    keep, report = FORMATS[fmt]
    Y, onset, peak = _sample_full(n, shift, rng)
    R = (peak - onset) + rng.normal(0, SD_REPORT, n) if report else np.full(n, np.nan)
    Y = np.where(np.array(keep, bool)[None], Y, np.nan)
    return Y, R, onset


def oracle_cue_onset(Y: np.ndarray, R: np.ndarray, fmt: str, shift: str) -> np.ndarray:
    """Posterior mean of onset for a doctor who knows this hospital's mechanisms and record format."""
    keep, report = FORMATS[fmt]
    a = 2.0 if shift == "s5_god_shifts_time" else 0.0
    inc = 5.0 if shift == "s4_longer_incubation" else 3.0
    m = np.array([a, a + inc, a + inc + 4.0])
    S = np.array([[1.0, 1.0, 1.0], [1.0, 1.49, 1.49], [1.0, 1.49, 2.49]])
    rows, offs, var, obs = [], [], [], []
    if keep[0] and shift not in ("s6_exposure_clock_broken", "s8_exposure_random_and_onset_as_peak"):
        rows.append([1, 0, 0]); offs.append(0.0); var.append(SD["k1"] ** 2); obs.append(Y[:, 0])
    if keep[1]:
        if shift in ("s3_onset_logged_as_peak", "s8_exposure_random_and_onset_as_peak"):
            rows.append([0, 0, 1]); offs.append(0.0); var.append(SD["k2"] ** 2); obs.append(Y[:, 1])
        elif shift != "s1_onset_clock_broken":
            rows.append([0, 1, 0]); offs.append(2.0 if shift == "s2_onset_logged_2d_late" else 0.0)
            var.append(SD["k2"] ** 2); obs.append(Y[:, 1])
    if keep[2]:
        rows.append([0, 0, 1]); offs.append(2.0 if shift == "s7_peak_logged_2d_late" else 0.0)
        var.append(SD["k3"] ** 2); obs.append(Y[:, 2])
    if report:
        rows.append([0, -1, 1]); offs.append(0.0); var.append(SD_REPORT ** 2); obs.append(R)
    H, c, V = np.array(rows, float), np.array(offs), np.diag(var)
    G = S[1] @ H.T @ np.linalg.inv(H @ S @ H.T + V)
    return m[1] + (np.stack(obs, 1) - (H @ m + c)) @ G


def majority_onset(Y: np.ndarray, R: np.ndarray, gaps) -> np.ndarray:
    """Majority vote: every record is turned into its own guess of onset with the normal hospital's average gaps
    between the records (exposure + gap, triage date, peak - gap, peak - the patient's report) and the median of the
    guesses is taken, so a single wrong record is outvoted. It needs no labels, only the normal hospital's records,
    and it treats every record as one equal vote."""
    g12, g23 = gaps
    guesses = np.stack([Y[:, 0] + g12, Y[:, 1], Y[:, 2] - g23, Y[:, 2] - R], 1)    # nan where a record is absent
    return np.nanmedian(guesses, 1)


@torch.no_grad()
def cue_encoder_onset(model: CueTimePFN, Yq, Rq, Yc, Rc, batch: int = 512) -> np.ndarray:
    """Onset estimate (clock-head mixture mean for event 2) from the cue encoder. Yq (n, 3), Rq (n,), Yc (n, K, 3),
    Rc (n, K): nan marks a cue the hospital does not keep."""
    out = []
    mask = torch.zeros(NMAX)
    mask[:3] = 1.0
    Y = np.concatenate([Yc, Yq[:, None]], 1)                             # (n, K1, 3)
    R = np.concatenate([Rc, Rq[:, None]], 1)                             # (n, K1)
    for i in range(0, len(Y), batch):
        y = torch.tensor(Y[i:i + batch], dtype=torch.float32)
        r = torch.tensor(R[i:i + batch], dtype=torch.float32)
        B, K1 = y.shape[:2]
        pc = (~torch.isnan(y)).float()
        u = torch.zeros(B, K1, 3)
        u[..., 2] = torch.nan_to_num(r)
        pu = torch.zeros(B, K1, 3)
        pu[..., 2] = (~torch.isnan(r)).float()
        padn = lambda x: F.pad(x, (0, NMAX - 3))
        zeros = torch.zeros(B, NMAX)
        zz = torch.zeros(B, K1, NMAX)
        b = dict(y=padn(torch.nan_to_num(y)), t=zeros, d=zeros, flags=zeros, aprec=zeros, mask=mask, N=3,
                 pc=padn(pc), pu=padn(pu), ps=zz, u=padn(u), cs=zz, sn=zz)
        _, aux = model.heads(b)
        logit, mean, _ = aux["pc"][:, 1].chunk(3, -1)
        out.append(((torch.softmax(logit, -1) * mean).sum(-1) * SCALE).numpy())
    return np.concatenate(out)


def cue_hospital_eval(cue_encoders: Dict[str, CueTimePFN], clock_encoders: Dict[str, TimePFN], K: int,
                      n: int = 4000, seed: int = 0) -> Dict:
    """Regret (excess squared onset error over the doctor who knows the hospital and its format) in every
    (format, shift) hospital. Every encoder's dose head (a + b * estimate) is fitted once, on the normal clocks-only
    hospital, and reused in every format. Clock-only encoders cannot read the report; where the triage clock is
    absent they get its normal-hospital mean in its place. The records-only regression is refitted, with labels, on
    the normal hospital of each format (it cannot be applied to columns it was not fitted on), which favours it."""
    from .time_transfer import encoder_onset
    rng = np.random.default_rng(seed)
    data = {}
    for fmt, s in CUE_HOSPITALS:
        Yq, Rq, on = sample_cue_hospital(n, fmt, s, rng)
        ctx = [sample_cue_hospital(n, fmt, s, rng) for _ in range(K)]
        data[fmt, s] = (Yq, Rq, np.stack([c[0] for c in ctx], 1), np.stack([c[1] for c in ctx], 1), on)
    k2_mean = float(np.nanmean(data["clocks", "s0_normal"][0][:, 1]))
    fill = lambda Y: np.where(np.isnan(Y), np.where(np.arange(3) == 1, k2_mean, 0.0), Y)
    ests = {}
    for name, m in cue_encoders.items():
        ests[name] = {h: cue_encoder_onset(m, d[0], d[1], d[2], d[3]) for h, d in data.items()}
    for name, m in clock_encoders.items():
        ests[name] = {h: encoder_onset(m, fill(d[0]), fill(d[2])) for h, d in data.items()}
    Y0 = data["clocks", "s0_normal"][0]
    gaps = (float(np.mean(Y0[:, 1] - Y0[:, 0])), float(np.mean(Y0[:, 2] - Y0[:, 1])))
    ests["majority vote"] = {h: majority_onset(d[0], d[1], gaps) for h, d in data.items()}
    bayes = {h: oracle_cue_onset(d[0], d[1], h[0], h[1]) for h, d in data.items()}
    mse_b = {h: float(np.mean((bayes[h] - d[4]) ** 2)) for h, d in data.items()}
    res = {}
    for name, e in ests.items():
        x0, on0 = e["clocks", "s0_normal"], data["clocks", "s0_normal"][4]
        a, bb = np.linalg.lstsq(np.c_[np.ones(n), x0], on0, rcond=None)[0]
        res[name] = {h: float(np.mean((a + bb * e[h] - d[4]) ** 2)) - mse_b[h] for h, d in data.items()}
    reg = {}
    for h, d in data.items():
        fmt = h[0]
        cols = lambda Y, R: np.c_[np.ones(len(Y)), Y[:, ~np.isnan(Y[0])], R[:, None]] if FORMATS[fmt][1] else \
            np.c_[np.ones(len(Y)), Y[:, ~np.isnan(Y[0])]]
        d0 = data.get((fmt, "s0_normal"))
        coef = np.linalg.lstsq(cols(d0[0], d0[1]), d0[4], rcond=None)[0]
        reg[h] = float(np.mean((cols(d[0], d[1]) @ coef - d[4]) ** 2)) - mse_b[h]
    res["records-only regression (refitted per format)"] = reg
    return {"regret": {k: {f"{h[0]} | {h[1]}": v for h, v in r.items()} for k, r in res.items()},
            "bayes_mse": {f"{h[0]} | {h[1]}": v for h, v in mse_b.items()}}
