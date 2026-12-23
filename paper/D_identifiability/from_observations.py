"""Can World 3's parameters be recovered from labelled observations? CPU only, free.

Normal-operation records with their true time, as the supervised training data hold them. Simple estimators, five
replicates of 5,000 records each:
  clock noise          standard deviation of clock minus true round time
  daylight             least-squares fit of light = max(0, cos(pi (t - 12 - phase) / half_day)) + noise
  body                 each record's cortisol and temperature offsets by grid search; the chronotype spread is
                       sqrt(cov(cortisol offset, temperature offset)), whose estimation errors are independent; one
                       source or two shows in the correlation of the two offsets (a two-source world is simulated as
                       a control); body noise from the residuals
  prior on T           share of times within 1.5 h of a dose time gives the uniform weight

    python paper/D_identifiability/from_observations.py
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from causal_worlds import time_of_day_world as w                # noqa: E402

OFFS = np.arange(-4.0, 4.0001, 0.02)


def offsets(y, t, curve):
    """Each record's offset o minimising the squared error of curve(t + o) against its rounds, and the residual SD."""
    sse = np.stack([((y - curve(t + o)) ** 2).sum(1) for o in OFFS], 1)              # (n, len(OFFS))
    i = sse.argmin(1)
    o = OFFS[i]
    res = y - curve(t + o[:, None])
    return o, res


def one(rng, n, two_sources=False):
    x = w.sample(n, w.Regime("normal"), rng)
    t = x["T"][:, None] - w.LAG[None]
    if two_sources:                                   # control world: temperature gets its own chronotype
        own = rng.normal(0, w.SD_CHRONO, n)
        x["temp"] = w.temperature(t + own[:, None]) + rng.normal(0, w.SD_BODY, t.shape)
    est = {}
    r = w.circ(x["clocks"] - t[..., None])
    est["clock noise (h)"] = float(r.std())
    est["server: mean clock offset (h)"] = float(r.mean())
    tt, yy = (t % 24.0).ravel(), x["light"].ravel()

    def f(p):
        return np.clip(np.cos(np.pi * (tt - 12.0 - p[0]) / p[1]), 0.0, None) - yy
    fit = least_squares(f, x0=[0.5, 11.0])
    est["daylight phase (h)"] = float(fit.x[0])
    est["daylight half-length (h)"] = float(fit.x[1])
    est["light noise"] = float(np.sqrt(np.mean(fit.fun ** 2) * len(yy) / (len(yy) - 2)))
    oc, rc = offsets(x["cort"], t, w.cortisol)
    ot, rt = offsets(x["temp"], t, w.temperature)
    R = t.shape[1]
    est["body noise"] = float(np.sqrt(np.mean(np.r_[rc.ravel(), rt.ravel()] ** 2) * R / (R - 1)))
    c = float(np.cov(oc, ot)[0, 1])
    est["chronotype spread (h)"] = float(np.sqrt(max(c, 0.0)))
    est["corr(cortisol offset, temperature offset)"] = float(np.corrcoef(oc, ot)[0, 1])
    est["cortisol phase error (h)"] = float(np.mean(oc))
    est["temperature phase error (h)"] = float(np.mean(ot))
    near = (np.abs(w.circ(x["T"][:, None] - w.TARGETS)) <= 1.5).any(1).mean()
    est["prior: uniform weight"] = float((1 - near) / (1 - 9 / 24))
    return est


if __name__ == "__main__":
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    truth = {"clock noise (h)": w.SD_CLOCK, "server: mean clock offset (h)": 0.0, "daylight phase (h)": 0.0,
             "daylight half-length (h)": 12.0, "light noise": w.SD_LIGHT, "body noise": w.SD_BODY,
             "chronotype spread (h)": w.SD_CHRONO, "corr(cortisol offset, temperature offset)": None,
             "cortisol phase error (h)": 0.0, "temperature phase error (h)": 0.0, "prior: uniform weight": 0.5}
    out = {}
    for world, two in (("World 3", False), ("control: body as two sources", True)):
        reps = [one(np.random.default_rng(100 + i), 5000, two) for i in range(5)]
        out[world] = {k: {"estimate": round(float(np.mean([r[k] for r in reps])), 4),
                          "spread across replicates": round(float(np.std([r[k] for r in reps], ddof=1)), 4),
                          "truth": truth[k]} for k in reps[0]}
        print(world)
        for k, v in out[world].items():
            print(f"  {k:44s} {v['estimate']:8.4f}  +- {v['spread across replicates']:.4f}   truth {v['truth']}")
    root = pathlib.Path(__file__).resolve().parents[2]
    (pathlib.Path(__file__).with_name("from_observations.json")).write_text(json.dumps(out, indent=1))
    print("saved from_observations.json")
