"""
Transfer: a time encoder trained only on a toy world of causally ordered events with fallible clocks, then frozen and
dropped into a hospital it has never seen.

Toy world. One task is one "place" with its own constants; its K+1 sequences share them.
    t_1 = m0 + s0 * z                                   first event: the origin is unknown
    t_i = t_(i-1) + d_i                                 each link has its own delay law (Gaussian or log-normal),
                                                        mean mu_i and spread cv_i * mu_i
    y_i = t_i + sigma_i * eps                           one clock per event, each with its own wobble
With probability p_break one clock is broken for the whole place, in one of three ways:
    random    y_j = b + s_b * eps                       unrelated to the event
    late      y_j = t_j + c + sigma_j * eps             a constant offset
    swapped   y_j = t_k + sigma_j * eps                 it records another event k
The encoder is TimePFN (pfn_time): it reads K unlabelled context sequences from the place plus a query and is trained
to output the query's true times. The control encoder is trained identically with p_break = 0.

Hospital. The patient world (patient_time_world): infection -> onset -> peak, read by k1 (exposure record), k2 (triage
onset date) and k3 (peak timestamp). A hospital is a place: the context is other patients' records from the same
hospital, never their true times. The decision is when to dose, dose = onset estimate + goal, so its regret is the
excess squared error of the onset estimate over a doctor who knows the hospital's mechanisms (Bayes for that hospital).
A dose head (linear calibration of an onset estimate) is fitted on the normal hospital only, so anything it does
right in a broken hospital has to come from the frozen encoder.
"""
from __future__ import annotations

import math
import os
import time
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn.functional as F

from .pfn_time import NMAX, SCALE, TimePFN, _logu, _save, default_cfg

# ----------------------------------------------------------------------------------------------- the toy world


def toy_cfg(**kw) -> Dict:
    cfg = default_cfg(K=48, d_model=96, n_layers=3, n_heads=4, ff=384, batch=128, warmup=300, lengths=[3, 4, 5],
                      m0=[-2.0, 2.0], s0=[0.3, 2.0], mu_link=[0.5, 6.0], cv_link=[0.1, 0.6], sigma=[0.05, 2.0],
                      p_break=0.5, lr=3e-4)
    cfg.update(kw)
    return cfg


def sample_toy(B: int, N: int, cfg: Dict, gen: torch.Generator, device, p_break: float) -> Dict:
    K1 = cfg["K"] + 1
    U = lambda *shape: torch.rand(*shape, generator=gen, device=device)
    Z = lambda *shape: torch.randn(*shape, generator=gen, device=device)
    lu = lambda shape, lo, hi: torch.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * U(*shape))
    m0 = cfg["m0"][0] + (cfg["m0"][1] - cfg["m0"][0]) * U(B)
    s0 = lu((B,), *cfg["s0"])
    mu = lu((B, N - 1), *cfg["mu_link"])
    cv = lu((B, N - 1), *cfg["cv_link"])
    z = Z(B, K1, N - 1)
    gauss = (U(B) < 0.5)[:, None, None]
    s_ln = torch.sqrt(torch.log1p(cv ** 2))[:, None]                     # log-normal with the same mean and spread
    d_ln = mu[:, None] * torch.exp(s_ln * z - 0.5 * s_ln ** 2)
    d_g = mu[:, None] + (cv * mu)[:, None] * z
    d = torch.where(gauss, d_g, d_ln)
    t1 = m0[:, None] + s0[:, None] * Z(B, K1)
    t = torch.cat([t1[..., None], t1[..., None] + d.cumsum(-1)], -1)     # (B, K1, N)
    sigma = lu((B, N), *cfg["sigma"])
    y = t + sigma[:, None] * Z(B, K1, N)
    # one broken clock per place, for a fraction p_break of places
    brk = U(B) < p_break
    j = torch.randint(0, N, (B,), generator=gen, device=device)
    kind = torch.randint(0, 3, (B,), generator=gen, device=device)
    onehot = F.one_hot(j, N).bool()[:, None, :]                          # (B, 1, N)
    span = t[..., -1].mean(1) - t[..., 0].mean(1)
    b = t[..., 0].mean(1) + span * U(B)
    y_rand = b[:, None, None] + (1 + 2 * U(B))[:, None, None] * Z(B, K1, N)
    c = torch.where(U(B) < 0.5, -1.0, 1.0) * (1 + 2 * U(B))
    y_late = y + c[:, None, None]
    k = (j + torch.randint(1, N, (B,), generator=gen, device=device)) % N   # another event
    y_swap = t.gather(-1, k[:, None, None].expand(B, K1, 1)) + sigma[:, None] * Z(B, K1, N)
    alt = torch.where((kind == 0)[:, None, None], y_rand, torch.where((kind == 1)[:, None, None], y_late, y_swap))
    y = torch.where(brk[:, None, None] & onehot, alt, y)
    pad = lambda x: F.pad(x, (0, NMAX - N))
    mask = torch.zeros(NMAX, device=device)
    mask[:N] = 1.0
    tq = t[:, -1]
    dq = torch.diff(F.pad(tq, (1, 0)), dim=-1)                           # d_1 = t_1 (origin 0 as reference)
    zeros = torch.zeros(B, NMAX, device=device)
    # t_all: every sequence's true times (unpadded), for worlds built on top of this one (time_cues); no extra draws
    return dict(y=pad(y), t=pad(tq), d=pad(dq), flags=zeros, aprec=zeros, mask=mask, N=N, t_all=t)


def train_encoder(cfg: Dict, seed: int, p_break: float, out_path: str, steps: int,
                  log: Callable[[str], None] = print, ckpt_every: int = 500) -> TimePFN:
    """CPU training of a TimePFN on the toy world; resumes from out_path if a checkpoint is there."""
    torch.manual_seed(seed)
    model = TimePFN(cfg)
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
        b = sample_toy(cfg["batch"], N, cfg, gen, "cpu", p_break)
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

SHIFTS = ["s0_normal", "s1_onset_clock_broken", "s2_onset_logged_2d_late", "s3_onset_logged_as_peak",
          "s4_longer_incubation", "s5_god_shifts_time", "s6_exposure_clock_broken", "s7_peak_logged_2d_late"]
SD = dict(k1=math.sqrt(1.01), k2=math.sqrt(0.26), k3=math.sqrt(0.10))


def sample_hospital(n: int, shift: str, rng: np.random.Generator):
    """n patients of one hospital (patient_time_world, a single decision, e* and r* combined)."""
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
    return np.stack([k1, k2, k3], 1), onset


def oracle_onset(Y: np.ndarray, shift: str) -> np.ndarray:
    """Posterior mean of onset for a doctor who knows this hospital's mechanisms (exact Gaussian conditioning)."""
    a = 2.0 if shift == "s5_god_shifts_time" else 0.0
    inc = 5.0 if shift == "s4_longer_incubation" else 3.0
    m = np.array([a, a + inc, a + inc + 4.0])                            # infection, onset, peak
    S = np.array([[1.0, 1.0, 1.0], [1.0, 1.49, 1.49], [1.0, 1.49, 2.49]])
    rows, offs, var, cols = [], [], [], []
    if shift != "s6_exposure_clock_broken":
        rows.append([1, 0, 0]); offs.append(0.0); var.append(SD["k1"] ** 2); cols.append(0)
    if shift == "s3_onset_logged_as_peak":
        rows.append([0, 0, 1]); offs.append(0.0); var.append(SD["k2"] ** 2); cols.append(1)
    elif shift != "s1_onset_clock_broken":
        rows.append([0, 1, 0]); offs.append(2.0 if shift == "s2_onset_logged_2d_late" else 0.0)
        var.append(SD["k2"] ** 2); cols.append(1)
    rows.append([0, 0, 1]); offs.append(2.0 if shift == "s7_peak_logged_2d_late" else 0.0)
    var.append(SD["k3"] ** 2); cols.append(2)
    H, c, V = np.array(rows, float), np.array(offs), np.diag(var)
    G = S[1] @ H.T @ np.linalg.inv(H @ S @ H.T + V)
    return m[1] + (Y[:, cols] - (H @ m + c)) @ G


@torch.no_grad()
def encoder_onset(model: TimePFN, Yq: np.ndarray, Yctx: np.ndarray, batch: int = 512) -> np.ndarray:
    """The frozen encoder's estimate of onset (event 2): the mean of its clock-head mixture for that event.
    Yq: (n, 3) query patients; Yctx: (n, K, 3) context patients from the same hospital."""
    out = []
    mask = torch.zeros(NMAX)
    mask[:3] = 1.0
    for i in range(0, len(Yq), batch):
        y = np.concatenate([Yctx[i:i + batch], Yq[i:i + batch, None]], 1)
        y = F.pad(torch.tensor(y, dtype=torch.float32), (0, NMAX - 3))
        zeros = torch.zeros(len(y), NMAX)
        b = dict(y=y, t=zeros, d=zeros, flags=zeros, aprec=zeros, mask=mask, N=3)
        _, aux = model.heads(b)
        logit, mean, _ = aux["pc"][:, 1].chunk(3, -1)
        out.append(((torch.softmax(logit, -1) * mean).sum(-1) * SCALE).numpy())
    return np.concatenate(out)


def hospital_eval(encoders: Dict[str, TimePFN], K: int, n: int = 4000, seed: int = 0) -> Dict:
    """Regret of each agent's dose in every hospital (excess squared onset error over the hospital-aware doctor).
    Heads are fitted on the normal hospital only."""
    rng = np.random.default_rng(seed)
    data = {}
    for s in SHIFTS:
        Yq, on = sample_hospital(n, s, rng)
        Yc = np.stack([sample_hospital(n, s, rng)[0] for _ in range(K)], 1)       # (n, K, 3)
        data[s] = (Yq, Yc, on)
    feats = {name: {s: encoder_onset(m, data[s][0], data[s][1]) for s in SHIFTS} for name, m in encoders.items()}
    feats["records only (normal-hospital regression)"] = {s: data[s][0] for s in SHIFTS}
    feats["trust the triage date (rule)"] = {s: data[s][0][:, 1] for s in SHIFTS}
    res, mse = {}, {"doctor who knows the hospital (Bayes)": {s: float(np.mean((oracle_onset(data[s][0], s) - data[s][2]) ** 2))
                                                                for s in SHIFTS}}
    for name, f in feats.items():
        X0 = f["s0_normal"].reshape(n, -1)
        A = np.c_[np.ones(n), X0]
        if name.endswith("(rule)"):
            coef = np.r_[0.0, 1.0]                                         # no fitting: the rule is the rule
        else:
            coef = np.linalg.lstsq(A, data["s0_normal"][2], rcond=None)[0]  # dose head, normal hospital only
        row, err = {}, {}
        for s in SHIFTS:
            X = np.c_[np.ones(n), f[s].reshape(n, -1)]
            est, on = X @ coef, data[s][2]
            orc = oracle_onset(data[s][0], s)
            err[s] = float(np.mean((est - on) ** 2))
            row[s] = err[s] - float(np.mean((orc - on) ** 2))
        res[name], mse[name] = row, err
    return {"regret": res, "mse": mse}
