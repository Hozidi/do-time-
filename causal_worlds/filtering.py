"""
Exact Bayesian filtering for linear-Gaussian worlds.

The latent state is the vector z of all exogenous terms. Under a shift hypothesis k every node is affine in
(z, a) (see World.reduced_form), so each observation is a linear-Gaussian measurement of z and the posterior
over z given a hypothesis is Gaussian (a Kalman filter with renewals instead of process noise). The posterior
over hypotheses comes from the running marginal likelihood of each Kalman filter. The result is the exact
posterior over (shift, z), hence over every hidden node, for any world whose mechanisms are linear and whose
exogenous dwell schedules are deterministic.

Observations are processed one scalar at a time (exact for Gaussians). An observation that is deterministic
given the past (for example a persistent hidden cause that is shown to the agent and was already seen) carries
no new information: it is skipped, unless it contradicts the hypothesis, which is then ruled out.
"""
from __future__ import annotations

from typing import Dict, List, Mapping

import numpy as np

from .world import World

_EPS_VAR = 1e-12


class ShiftFilter:
    """Posterior over (shift hypothesis, exogenous state) for n parallel episodes, given what `tier` observes."""

    def __init__(self, world: World, hyps: List[str], tier: str, n: int):
        if not world.is_linear_gaussian():
            raise NotImplementedError("exact filtering needs linear mechanisms and deterministic dwell schedules")
        self.world, self.hyps, self.tier, self.n = world, list(hyps), tier, n
        E = len(world.exogenous)
        self.sd2 = np.array([e.sd ** 2 for e in world.exogenous])
        self.rf = {k: world.reduced_form(k) for k in self.hyps}
        self.m = {k: np.zeros((n, E)) for k in self.hyps}
        self.P = {k: np.repeat(np.diag(self.sd2)[None], n, axis=0) for k in self.hyps}
        self.logp = {k: np.zeros(n) for k in self.hyps}
        self.dims = {k: np.zeros(n) for k in self.hyps}     # number of density (non-point-mass) factors so far
        self.signals = world.observed_signals(tier)
        self.t = -1
        self._act = np.zeros((n, len(world.action_nodes)))

    def _renew(self, m: np.ndarray, P: np.ndarray, t: int):
        for i, e in enumerate(self.world.exogenous):
            if e.renews_at(t):
                m[:, i] = 0.0
                if P is not None:
                    P[:, i, :] = 0.0
                    P[:, :, i] = 0.0
                    P[:, i, i] = self.sd2[i]

    def observe(self, obs: Mapping[str, np.ndarray]):
        """Condition on one time step's observation (a dict with every node; only the tier's signals are used)."""
        self.t += 1
        self._act = np.stack([np.asarray(obs[a], float) for a in self.world.action_nodes], 1)
        for k in self.hyps:
            m, P, rf = self.m[k], self.P[k], self.rf[k]
            if self.t > 0:
                self._renew(m, P, self.t)
            for v in self.signals:
                h = rf.alpha[v]
                y = np.asarray(obs[v], float)
                r = y - (m @ h + self._act @ rf.gamma[v] + rf.delta[v])
                Ph = np.einsum("nij,j->ni", P, h)
                S = Ph @ h
                ok = S > _EPS_VAR
                Ss = np.where(ok, S, 1.0)
                K = Ph / Ss[:, None]
                m += np.where(ok[:, None], K * r[:, None], 0.0)
                P -= np.where(ok[:, None, None], K[:, :, None] * Ph[:, None, :], 0.0)
                ll = -0.5 * (np.log(2 * np.pi * Ss) + r ** 2 / Ss)
                refuted = ~ok & (np.abs(r) > 1e-6 * (1.0 + np.abs(y)))
                self.logp[k] = self.logp[k] + np.where(ok, ll, np.where(refuted, -np.inf, 0.0))
                self.dims[k] = self.dims[k] + ok

    # ---- posteriors ------------------------------------------------------------------------
    def posterior_shift(self) -> np.ndarray:
        """P(shift | history) under a uniform prior over the hypotheses. A hypothesis under which some observation
        was a point mass that matched exactly (e.g. a hard intervention do(F = c)) has fewer density factors and
        dominates any hypothesis that only gave that observation a density, as the exact posterior requires."""
        lp = np.stack([self.logp[k] for k in self.hyps], 1)
        d = np.stack([self.dims[k] for k in self.hyps], 1)
        dmin = np.where(np.isfinite(lp), d, np.inf).min(1, keepdims=True)
        lp = np.where(d <= dmin, lp, -np.inf)
        mx = lp.max(1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        p = np.exp(lp - mx)
        s = p.sum(1, keepdims=True)
        return np.where(s > 0, p / np.where(s > 0, s, 1.0), 1.0 / len(self.hyps))

    def posterior_mean(self, node: str) -> np.ndarray:
        """E[node at the current step | history], mixing over shift hypotheses."""
        p = self.posterior_shift()
        cols = [self.m[k] @ self.rf[k].alpha[node] + self._act @ self.rf[k].gamma[node] + self.rf[k].delta[node]
                for k in self.hyps]
        return (p * np.stack(cols, 1)).sum(1)

    def optimum(self, ystar: np.ndarray, passive: float = 0.0):
        """Continuous Bayes-optimal next action under squared loss on the target, and the curvature gamma^2.

        E[(Y - y*)^2 | h, a] = sum_k p_k [(g_k a + mu_k - y*)^2 + v_k], with mu_k the predicted target without the
        action's contribution. It is quadratic in a, minimised at a* = sum_k p_k g_k (y* - mu_k) / sum_k p_k g_k^2,
        and the best grid action is the grid point nearest to a*.
        """
        w = self.world
        if len(w.action_nodes) != 1:
            raise NotImplementedError("pi*_O is implemented for a single actuator")
        p = self.posterior_shift()
        num = np.zeros(self.n)
        den = np.zeros(self.n)
        for j, k in enumerate(self.hyps):
            m = self.m[k].copy()
            self._renew(m, None, self.t + 1)       # renewed terms have mean zero at the next step
            rf = self.rf[k]
            g = float(rf.gamma[w.target][0])
            mu = m @ rf.alpha[w.target] + rf.delta[w.target]
            num = num + p[:, j] * g * (ystar - mu)
            den = den + p[:, j] * g * g
        a = np.where(den > 0, num / np.where(den > 0, den, 1.0), passive)
        return a, den
