"""
Sensitivity sweep of the kidney world (CPU, about 25 minutes; one seed per world; not pre-registered).

Each world changes one of our own modelling choices and retrains the three agents of kidney_train_agents.py:
  visits not aimed at the events      all eight visits spread at random
  narrower diet range (0.8 to 1.25)   smaller breaks
  wider diet range (0.5 to 2.0)       larger breaks
  larger secretion share (20 to 30 %) then the world is recalibrated to CKD-EPI's published accuracy
  visit-to-visit noise x1.5           noisier markers

    python examples/kidney_sweep.py

Writes results_kidney_sweep.json, one world at a time (a stopped run keeps the worlds already done).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import kidney_time as KT
from causal_worlds import kidney_world as KW

CONDS = {
    "visits not aimed at the events": dict(targeted=False),
    "narrower diet range (0.8 to 1.25)": dict(params=dict(g_lo=0.8, g_hi=1.25)),
    "wider diet range (0.5 to 2.0)": dict(params=dict(g_lo=0.5, g_hi=2.0)),
    "larger secretion share (20 to 30 %), recalibrated": dict(params=dict(s_lo=0.20, s_hi=0.30), recal=True),
    "visit-to-visit noise x1.5": dict(within=1.5),
}
ARMS = {"aware doctor (knows the intervention)": (KT.KINDS, True),
        "trained across interventions": (KT.KINDS, False),
        "trained without clock breaks": (("normal", "injury"), False)}
REF = "aware doctor (knows the intervention)"


def main():
    torch.set_num_threads(2)
    base = KW.calibrate(np.random.default_rng(0), n=8000)
    out, path = {}, ROOT / "results_kidney_sweep.json"
    for cname, c in CONDS.items():
        t0 = time.time()
        # change the world: module-level switches of kidney_time, and a copy of the parameters
        KT.TARGETED = c.get("targeted", True)
        KT.SD_CR_WITHIN, KT.SD_CYS_WITHIN = 0.06 * c.get("within", 1.0), 0.047 * c.get("within", 1.0)
        p = KW.Params(**{**base.__dict__, **c.get("params", {})})
        if c.get("recal"):
            p = KW.calibrate(np.random.default_rng(0), n=8000, p=KW.Params(**{**KW.Params().__dict__, **c["params"]}))
        models = {nm: KT.train_agent(kinds, aware, n_patients=80000, steps=5000, rng_seed=7 + i, p=p, log=lambda s: None)
                  for i, (nm, (kinds, aware)) in enumerate(ARMS.items())}
        rows = {}
        for kind in KT.KINDS:
            x = KT.sample(3000, kind, np.random.default_rng(500 + KT.KINDS.index(kind)), p)
            r = {"CKD-EPI creatinine": KT.evaluate(x, KT.lab_egfr(x)["CKD-EPI creatinine"])}
            for nm, (m, norm) in models.items():
                r[nm] = KT.evaluate(x, KT.agent_estimate(m, norm, x, aware=nm.startswith("aware")))
            rows[kind] = r
        out[cname] = {"params": p.__dict__, "within": [KT.SD_CR_WITHIN, KT.SD_CYS_WITHIN], "targeted": KT.TARGETED,
                      "rows": rows}
        json.dump(out, open(path, "w"), indent=1, default=float)
        g = {nm: max(rows[k][REF]["progression_acc"] - rows[k][nm]["progression_acc"] for k in KT.KINDS)
             for nm in ("trained across interventions", "trained without clock breaks")}
        print(f"{cname}: {time.time() - t0:.0f} s | worst gap: across {g['trained across interventions']:.1f}, "
              f"without {g['trained without clock breaks']:.1f}", flush=True)
    KT.TARGETED = True                                   # put the defaults back
    KT.SD_CR_WITHIN, KT.SD_CYS_WITHIN = 0.06, 0.047


if __name__ == "__main__":
    main()
