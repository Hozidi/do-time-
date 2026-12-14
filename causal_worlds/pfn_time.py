"""
Experiment 1: a prior-fitted network (PFN) over latent event times, with one backbone and three output heads.

One task is one setting with its own unknown constants:
    d_i ~ delay law with mean mu and SD tau,  i = 1..N, along the causal chain 1 -> 2 -> ... -> N
    t_i = d_1 + ... + d_i                       (the origin t_0 = 0 is known)
    y_i = t_i + sigma_i * eps_i                 (sigma_i = sigma = r * tau, or sigma_a for an anchored event)
The network sees K unlabelled context sequences of clock readings y from the task (never their true times) plus one
query sequence, and outputs a density over the query's true times t. It has to work out mu, tau and sigma, that is
how much the watches wobble, from the context alone. The three heads read the same query representation:
    clock   independent mixture densities, one per t_i         (independent in clock coordinates)
    delay   independent mixture densities, one per d_i         (independent in delay coordinates)
    joint   p(d_1) p(d_2 | d_1) ... p(d_N | d_<N)              (order first: autoregressive along the chain)
Every head sees the same inputs: the query representation plus the query's own readings. An anchored clock comes with
its precision stated (a spec sheet); ordinary clocks' wobble has to be inferred from the context.
In the Gaussian family the exact posterior is closed-form, so each head's gap to it can be checked against theory:
the clock head's gap is the total correlation in clock coordinates, the delay head's the total correlation in delay
coordinates, and the joint head's is zero (Propositions 1 to 3).

Training data depend only on (seed, step), so a run resumed from a checkpoint continues exactly where it stopped.
"""
from __future__ import annotations

import json
import math
import os
import time
from itertools import product
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pfn_theory import (ANCHORS, FAMILIES, LENGTHS, NMAX, learned_crossover, summarise,  # noqa: F401
                         theory_crossover, theory_gaps)
SCALE = 4.0                     # times are divided by this inside the network; NLLs are reported in original units
LOG2PI = math.log(2 * math.pi)


def default_cfg(**kw) -> Dict:
    cfg = dict(K=64, d_model=192, n_layers=6, n_heads=6, ff=768, M=6, batch=256, steps=100_000, lr=3e-4, wd=0.01,
               warmup=2000, clip=1.0, max_minutes=80.0, ckpt_minutes=5.0, ckpt_every_steps=0, log_every=1000,
               auto_steps=True, calibrate_at=300,
               lengths=LENGTHS, families=FAMILIES, anchors=ANCHORS,
               p_family=[0.55, 0.15, 0.15, 0.15], p_anchor=[0.5, 0.25, 0.25],
               mu=[0.5, 2.0], cv_gauss=[0.2, 1.0], r=[0.1, 5.0], anchor_ratio=[1e-3, 3e-2],
               n_eval=8192, eval_samples=32, eval_batch=512)
    cfg.update(kw)
    return cfg


# ----------------------------------------------------------------------------------------------- the prior

def _logu(B, lo, hi, gen, device):
    return torch.exp(torch.empty(B, device=device).uniform_(math.log(lo), math.log(hi), generator=gen))


def sample_tasks(B: int, N: int, family: str, anchor: str, cfg: Dict, gen: torch.Generator, device) -> Dict:
    """B tasks, each with K context sequences and one query (the last of K+1). Padded to NMAX events."""
    K = cfg["K"]
    mu = _logu(B, *cfg["mu"], gen, device)
    z = torch.randn(B, K + 1, N, generator=gen, device=device)
    if family == "gauss":
        tau = mu * _logu(B, *cfg["cv_gauss"], gen, device)
        d = mu[:, None, None] + tau[:, None, None] * z
    else:
        s = float(family[4:])
        tau = mu * math.sqrt(math.exp(s * s) - 1.0)
        d = mu[:, None, None] * torch.exp(s * z - 0.5 * s * s)
    t = d.cumsum(-1)
    r = _logu(B, *cfg["r"], gen, device)
    sigma = r * tau
    sig_a = tau * _logu(B, *cfg["anchor_ratio"], gen, device)
    sd = sigma[:, None].expand(B, N).clone()
    flags = torch.zeros(B, N, device=device)
    if anchor != "none":
        j = 0 if anchor == "first" else N - 1
        sd[:, j], flags[:, j] = sig_a, 1.0
    y = t + sd[:, None, :] * torch.randn(B, K + 1, N, generator=gen, device=device)
    pad = lambda x: F.pad(x, (0, NMAX - N))
    # an anchored clock comes with its precision on the label (its spec sheet); ordinary clocks' wobble must be
    # inferred from the context
    aprec = flags * torch.log(sd / SCALE) / 10.0
    mask = torch.zeros(NMAX, device=device)
    mask[:N] = 1.0
    return dict(y=pad(y), t=pad(t[:, K]), d=pad(d[:, K]), flags=pad(flags), aprec=pad(aprec), sd=pad(sd),
                mask=mask, N=N,
                mu=mu, tau=tau, sigma=sigma, sig_a=sig_a, r=r, family=family, anchor=anchor)


# ----------------------------------------------------------------------------------------------- the network

def mdn_place(params: torch.Tensor, ref: torch.Tensor, flag: torch.Tensor, aprec: torch.Tensor) -> torch.Tensor:
    """Turn raw outputs into mixture parameters. For an anchored event each mean sits at the reference reading plus
    an offset in units of the component's own scale, so a head can pin it as tightly as the anchor's clock allows.
    Otherwise mean = g * reference + offset with a learned gate g in (0, 1): near 1 when the clocks are sharp (trust
    the reading), near 0 when they are noisy (fall back on what the context says about the delays).
    An anchored event's log-scales are also measured from the anchor's stated precision, so every head starts out
    pinned to it and has to learn to widen where its coordinates cannot express the constraint.
    ref, flag, aprec: (...,); params (..., 4M) = logits, offsets, log-scales, gate logits."""
    logit, raw, ls, gate = params.chunk(4, -1)
    f = flag[..., None]
    # upper bound: no component may be wider than e^1.5 = 4.5 scaled units (18 time units), several times any
    # posterior spread in the prior; without it, near-zero-weight components drift to absurd widths that barely
    # move the NLL but wreck anything computed from samples (CRPS, order violations)
    ls = (ls + f * 10.0 * aprec[..., None]).clamp(-14.0, 1.5)
    mean = (1 - f) * (torch.sigmoid(gate) * ref[..., None] + raw) + f * (ref[..., None] + raw * ls.exp())
    return torch.cat([logit, mean, ls], -1)


def mdn_logp(params: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Log density of x under a Gaussian mixture; params (..., 3M) = logits, means, log-scales."""
    logit, mean, ls = params.chunk(3, -1)
    lp = -0.5 * ((x[..., None] - mean) / ls.exp()) ** 2 - ls - 0.5 * LOG2PI
    return torch.logsumexp(F.log_softmax(logit, -1) + lp, -1)


def mdn_sample(params: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    logit, mean, ls = params.chunk(3, -1)
    flat = F.softmax(logit, -1).reshape(-1, logit.shape[-1])
    k = torch.multinomial(flat, 1, generator=gen).reshape(logit.shape[:-1] + (1,))
    m, s = mean.gather(-1, k)[..., 0], ls.gather(-1, k)[..., 0].exp()
    return m + s * torch.randn(m.shape, generator=gen, device=m.device)


class TimePFN(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        D, M = cfg["d_model"], cfg["M"]
        self.M = M
        self.enc = nn.Sequential(nn.Linear(7 * NMAX, D), nn.GELU(), nn.Linear(D, D))
        self.qtype = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, cfg["n_heads"], cfg["ff"], dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.backbone = nn.TransformerEncoder(layer, cfg["n_layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        # every head reads the same thing: the query representation plus the query's own readings
        qin = D + 4 * NMAX
        self.clock = nn.Sequential(nn.Linear(qin, 2 * D), nn.GELU(), nn.Linear(2 * D, 2 * D), nn.GELU(),
                                   nn.Linear(2 * D, NMAX * 4 * M))
        self.delay = nn.Sequential(nn.Linear(qin, 2 * D), nn.GELU(), nn.Linear(2 * D, 2 * D), nn.GELU(),
                                   nn.Linear(2 * D, NMAX * 4 * M))
        # joint head input: h, position one-hot, earlier delays and their mask, query readings minus the current
        # time, anchor flags, current time
        self.joint = nn.Sequential(nn.Linear(D + 6 * NMAX + 1, 2 * D), nn.GELU(), nn.Linear(2 * D, 2 * D), nn.GELU(),
                                   nn.Linear(2 * D, 4 * M))

    def represent(self, y, flags, aprec, mask):
        B, K1, _ = y.shape
        ys = y / SCALE * mask
        dy = torch.diff(F.pad(ys, (1, 0)), dim=-1) * mask
        # squares and lag-1 products of the gaps: averaged over the context by attention they become the gap
        # variances and the zig-zag covariance, from which the clock wobble and the delay spread can be read
        lag = F.pad(dy[..., :-1] * dy[..., 1:], (0, 1))
        feat = torch.cat([ys, dy, dy ** 2, lag, flags[:, None].expand(B, K1, NMAX),
                          aprec[:, None].expand(B, K1, NMAX), mask.expand(B, K1, NMAX)], -1)
        x = self.enc(feat)
        x = x + F.pad(self.qtype[None, None], (0, 0, K1 - 1, 0))      # mark the query token
        am = torch.zeros(K1, K1, dtype=torch.bool, device=y.device)
        am[:-1, -1] = True                                             # context tokens do not read the query
        return self.norm(self.backbone(x, mask=am)[:, -1])

    def _joint_feats(self, h, dprev, step_mask, yq, flags, mask, aprec):
        """Features for the joint head's factor at every position i, given earlier delays dprev (scaled)."""
        B = h.shape[0]
        eye = torch.eye(NMAX, device=h.device)
        lower = torch.tril(torch.ones(NMAX, NMAX, device=h.device), -1)          # [i, j] = 1 if j < i
        prev = dprev[:, None, :] * lower[None]                                    # (B, NMAX, NMAX)
        tcur = prev.sum(-1, keepdim=True)                                         # t_{i-1}
        rem = (yq[:, None, :] - tcur) * mask
        return torch.cat([h[:, None].expand(B, NMAX, h.shape[1]), eye[None].expand(B, NMAX, NMAX), prev,
                          lower[None].expand(B, NMAX, NMAX) * step_mask, rem,
                          flags[:, None].expand(B, NMAX, NMAX), tcur, aprec[:, None].expand(B, NMAX, NMAX)], -1)

    def heads(self, b: Dict):
        """Per-task NLL (scaled units) of the query's true times under each head, plus what sampling needs."""
        mask = b["mask"]
        h = self.represent(b["y"], b["flags"], b["aprec"], mask)
        B = h.shape[0]
        t = b["t"] / SCALE
        d = b["d"] / SCALE
        yq = b["y"][:, -1] / SCALE * mask
        dyq = torch.diff(F.pad(yq, (1, 0)), dim=-1) * mask
        fl = b["flags"]
        q = torch.cat([h, yq, dyq, fl, b["aprec"]], -1)
        ap = b["aprec"]
        pc = mdn_place(self.clock(q).view(B, NMAX, -1), yq, fl, ap)      # clock head: around each reading
        pd = mdn_place(self.delay(q).view(B, NMAX, -1), dyq, fl, ap)     # delay head: around each reading's gap
        pj = self._joint_params(h, d * mask, yq, fl, mask, b["aprec"])   # joint head: around y_i - t_{i-1}
        nll = {k: -(mdn_logp(p, x) * mask).sum(-1) for k, p, x in (("clock", pc, t), ("delay", pd, d),
                                                                     ("joint", pj, d))}
        return nll, dict(h=h, pc=pc, pd=pd, yq=yq)

    def _joint_params(self, h, dprev, yq, flags, mask, aprec):
        feats = self._joint_feats(h, dprev, mask, yq, flags, mask, aprec)
        rem = feats[..., h.shape[1] + 3 * NMAX: h.shape[1] + 4 * NMAX]       # [i, j] = y_j - t_{i-1}
        ref = torch.diagonal(rem, dim1=-2, dim2=-1)                           # y_i - t_{i-1}
        return mdn_place(self.joint(feats), ref, flags, aprec)

    @torch.no_grad()
    def sample(self, b: Dict, aux: Dict, S: int, gen: torch.Generator) -> Dict:
        """S samples of the query's times from each head, in original units: (B, S, NMAX)."""
        mask, N = b["mask"], b["N"]
        B = aux["h"].shape[0]
        rep = lambda x: x.repeat_interleave(S, 0)
        tc = mdn_sample(rep(aux["pc"]), gen) * mask
        dd = mdn_sample(rep(aux["pd"]), gen) * mask
        h, yq, flags, aprec = rep(aux["h"]), rep(aux["yq"]), rep(b["flags"]), rep(b["aprec"])
        dj = torch.zeros(B * S, NMAX, device=h.device)
        for i in range(N):
            dj[:, i] = mdn_sample(self._joint_params(h, dj, yq, flags, mask, aprec)[:, i], gen)
        out = {"clock": tc, "delay": dd.cumsum(-1) * mask, "joint": dj.cumsum(-1) * mask}
        return {k: (v * SCALE).view(B, S, NMAX) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------- exact posterior

def exact_gauss(b: Dict):
    """Closed-form posterior for the Gaussian family with the true constants: the query's NLL under it, and the
    total correlation of the posterior in clock coordinates and in delay coordinates (the theory gaps)."""
    N = b["N"]
    f = lambda x: x.double()
    y, t, sd = f(b["y"][:, -1, :N]), f(b["t"][:, :N]), f(b["sd"][:, :N])
    mu, tau = f(b["mu"]), f(b["tau"])
    Dm = torch.eye(N, dtype=torch.float64, device=y.device) - torch.diag(torch.ones(N - 1, dtype=torch.float64,
                                                                                    device=y.device), -1)
    P0 = (Dm.T @ Dm)[None] / tau[:, None, None] ** 2
    J = torch.diag_embed(1 / sd ** 2) + P0
    m0 = mu[:, None] * torch.arange(1, N + 1, dtype=torch.float64, device=y.device)[None]
    rhs = y / sd ** 2 + (P0 @ m0[..., None])[..., 0]
    L = torch.linalg.cholesky(J)
    m = torch.cholesky_solve(rhs[..., None], L)[..., 0]
    e = t - m
    quad = ((L.transpose(-1, -2) @ e[..., None])[..., 0] ** 2).sum(-1)
    logdetJ = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    nll = 0.5 * (quad - logdetJ + N * LOG2PI)
    S = torch.cholesky_inverse(L)
    tc_clock = 0.5 * (torch.log(torch.diagonal(S, dim1=-2, dim2=-1)).sum(-1) + logdetJ)
    Sd = Dm[None] @ S @ Dm.T[None]
    tc_delay = 0.5 * (torch.log(torch.diagonal(Sd, dim1=-2, dim2=-1)).sum(-1) + logdetJ)
    return nll.float(), tc_clock.float(), tc_delay.float()


# ----------------------------------------------------------------------------------------------- training

def _lr(step: int, cfg: Dict, total: int) -> float:
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    frac = min(1.0, (step - cfg["warmup"]) / max(1, total - cfg["warmup"]))
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def _condition(cfg: Dict, seed: int, step: int):
    rng = np.random.default_rng([seed, step])
    return (int(rng.choice(cfg["lengths"])), str(rng.choice(cfg["families"], p=cfg["p_family"])),
            str(rng.choice(cfg["anchors"], p=cfg["p_anchor"])))


def _save(path: str, state: Dict):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)       # atomic: a crash mid-save never leaves a half-written checkpoint


def train_and_eval(cfg: Dict, seed: int, out_dir: str, device: str = "cpu",
                   on_commit: Optional[Callable[[], None]] = None, log: Callable[[str], None] = print,
                   stop_after_steps: Optional[int] = None) -> Dict:
    """Train (resuming from out_dir/ckpt.pt if present), then evaluate and save eval.npz and summary.json.
    stop_after_steps only exists for the resume test: it returns early as if the machine had died."""
    os.makedirs(out_dir, exist_ok=True)
    commit = on_commit or (lambda: None)
    summ_path, ckpt_path = os.path.join(out_dir, "summary.json"), os.path.join(out_dir, "ckpt.pt")
    if os.path.exists(summ_path):
        log(f"[seed {seed}] already finished; returning the saved summary")
        with open(summ_path) as f:
            return json.load(f)
    with open(os.path.join(out_dir, "cfg.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    torch.manual_seed(seed)
    model = TimePFN(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    step, elapsed, curve, done, total, calibrated = 0, 0.0, [], False, cfg["steps"], not cfg.get("auto_steps")
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, elapsed, curve, done = st["step"], st["elapsed"], st["curve"], st["done"]
        total, calibrated = st["total"], st["calibrated"]
        log(f"[seed {seed}] resumed at step {step} ({elapsed / 60:.1f} min already trained)")
    n_par = sum(p.numel() for p in model.parameters())
    log(f"[seed {seed}] TimePFN with {n_par / 1e6:.2f}M parameters on {device}; up to {total} steps")

    def checkpoint(final=False):
        _save(ckpt_path, dict(model=model.state_dict(), opt=opt.state_dict(), step=step, total=total,
                              calibrated=calibrated, elapsed=elapsed + time.time() - t0, curve=curve, done=final))
        commit()

    gen = torch.Generator(device=device)
    t0, last_ckpt, run_loss, n_loss = time.time(), time.time(), 0.0, 0
    model.train()
    step0 = step
    while not done and step < total:
        if elapsed + time.time() - t0 > cfg["max_minutes"] * 60:
            log(f"[seed {seed}] time cap of {cfg['max_minutes']} min reached at step {step}; moving to evaluation")
            break
        N, fam, anc = _condition(cfg, seed, step)
        gen.manual_seed(seed * 1_000_003 + step)
        b = sample_tasks(cfg["batch"], N, fam, anc, cfg, gen, device)
        for g in opt.param_groups:
            g["lr"] = _lr(step, cfg, total)
        nll, _ = model.heads(b)
        loss = (nll["clock"] + nll["delay"] + nll["joint"]).mean() / N
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        step += 1
        run_loss, n_loss = run_loss + float(loss.detach()), n_loss + 1
        if not calibrated and step - step0 >= cfg["calibrate_at"]:
            # fit the schedule to the time cap once, from the measured speed; the choice is saved with the run, so a
            # resumed run keeps it (it is made before warm-up ends, when the schedule does not depend on it yet)
            rate = (time.time() - t0) / (step - step0)
            total = int(min(cfg["steps"], 0.92 * (cfg["max_minutes"] * 60 - elapsed) / rate + step))
            calibrated = True
            log(f"[seed {seed}] {1000 * rate:.0f} ms per step: schedule set to {total} steps to fit "
                f"{cfg['max_minutes']} min")
        if step % cfg["log_every"] == 0 or step == total:
            curve.append((step, run_loss / n_loss))
            log(f"  [seed {seed}] step {step}/{total}  loss {run_loss / n_loss:.4f}  "
                f"({(elapsed + time.time() - t0) / 60:.1f} min)")
            run_loss, n_loss = 0.0, 0
        every = cfg.get("ckpt_every_steps", 0)
        if (every and step % every == 0) or time.time() - last_ckpt > cfg["ckpt_minutes"] * 60:
            checkpoint()
            last_ckpt = time.time()
            log(f"  [checkpoint] seed {seed} step {step} saved")
        if stop_after_steps is not None and step >= stop_after_steps:
            return {"stopped_at": step}
    if not done:
        checkpoint(final=True)
        elapsed += time.time() - t0
        t0 = time.time()
    log(f"[seed {seed}] training finished at step {step}; evaluating")
    model.eval()
    ev = evaluate(model, cfg, device)
    np.savez_compressed(os.path.join(out_dir, "eval.npz"), **ev)
    summ = summarise(ev)
    summ.update(seed=seed, steps_done=step, train_minutes=round(elapsed / 60, 1))
    with open(summ_path, "w") as f:
        json.dump(summ, f, indent=1)
    commit()
    return summ


# ----------------------------------------------------------------------------------------------- evaluation

def _crps(samples, t, mask):
    """Mean over events of the sample CRPS of each marginal: E|X - t| - E|X - X'| / 2."""
    a = (samples - t[:, None]).abs().mean(1)
    b = (samples[:, :, None] - samples[:, None, :]).abs().mean((1, 2))
    return ((a - 0.5 * b) * mask).sum(-1) / mask.sum()


@torch.no_grad()
def evaluate(model: TimePFN, cfg: Dict, device) -> Dict[str, np.ndarray]:
    """Fixed evaluation set (the same for every seed): n_eval tasks for every length x family x anchor."""
    cols = {k: [] for k in ("N", "family", "anchor", "r", "tau", "mu", "anchor_ratio", "nll_clock", "nll_delay",
                            "nll_joint", "nll_exact", "tc_clock", "tc_delay", "viol_clock", "viol_delay",
                            "viol_joint", "crps_clock", "crps_delay", "crps_joint")}
    gen, sgen = torch.Generator(device=device), torch.Generator(device=device)
    for N, fam, anc in product(cfg["lengths"], cfg["families"], cfg["anchors"]):
        ci = (LENGTHS.index(N) * len(FAMILIES) + FAMILIES.index(fam)) * len(ANCHORS) + ANCHORS.index(anc)
        done = 0
        while done < cfg["n_eval"]:
            B = min(cfg["eval_batch"], cfg["n_eval"] - done)
            gen.manual_seed(7_000_003 + 1009 * ci + done)
            sgen.manual_seed(9_000_011 + 1009 * ci + done)
            b = sample_tasks(B, N, fam, anc, cfg, gen, device)
            nll, aux = model.heads(b)
            shift = N * math.log(SCALE)                           # back to original units
            sm = model.sample(b, aux, cfg["eval_samples"], sgen)
            mask = b["mask"]
            if fam == "gauss":
                ne, tcc, tcd = exact_gauss(b)
            else:
                ne = tcc = tcd = torch.full((B,), float("nan"), device=device)
            for k in ("clock", "delay", "joint"):
                ts = sm[k][..., :N]
                cols[f"nll_{k}"].append(nll[k] + shift)
                cols[f"viol_{k}"].append((ts[..., 1:] < ts[..., :-1]).any(-1).float().mean(1))
                cols[f"crps_{k}"].append(_crps(sm[k], b["t"], mask))
            for k, v in (("N", torch.full((B,), N)), ("family", torch.full((B,), FAMILIES.index(fam))),
                         ("anchor", torch.full((B,), ANCHORS.index(anc))), ("r", b["r"]), ("tau", b["tau"]),
                         ("mu", b["mu"]), ("anchor_ratio", b["sig_a"] / b["tau"]), ("nll_exact", ne),
                         ("tc_clock", tcc), ("tc_delay", tcd)):
                cols[k].append(v)
            done += B
    return {k: torch.cat([x.float().cpu() for x in v]).numpy() for k, v in cols.items()}
