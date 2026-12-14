"""
Kidney world, one visit: calibration and the attainability table (CPU, about a minute).

For each kind of patient (normal, trimethoprim, diet, steroids), 1,500 simulated patients are read by:
  the aware doctor          a Bayes reader told which intervention the patient has (the best possible reading)
  the robust ideal          a Bayes reader that knows the family of interventions but not which one is active
  the same, ignoring body size
  the clean ideal           a Bayes reader whose world has no interventions at all
  the three CKD-EPI equations
The gap "aware doctor minus robust ideal" is the regret no single reader can avoid (the attainability condition):
small for the below-60 call, larger for the exact stage on diet patients.

    python examples/kidney_single_visit.py

Writes results_kidney_attainability_single.json at the repository root.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import kidney_world as K


def main():
    p = K.calibrate(np.random.default_rng(0), n=8000)      # fit K, sd_cr, sd_cys to CKD-EPI's published accuracy
    print(f"calibrated: K={p.K:.3f} sd_cr={p.sd_cr:.2f} sd_cys={p.sd_cys:.2f}")
    rows = {}
    for kind in K.KINDS:
        x = K.sample(1500, kind, np.random.default_rng(100 + K.KINDS.index(kind)), p)   # a fixed seed per kind
        readers = {
            "aware doctor": K.posterior(x, [kind], p=p),
            "robust ideal": K.posterior(x, list(K.KINDS), K.PRIOR, p=p),
            "robust ideal, ignoring body size": K.posterior(x, list(K.KINDS), K.PRIOR, p=p, use_weight=False),
        }
        r = {}
        for name, post in readers.items():
            d = K.read(post)
            r[name] = K.scores(x, d["stage"], d["below60"], d["gfr"])
        r.update(K.equation_scores(x))
        clean = K.read(K.posterior(x, ["normal"], p=p))
        r["clean ideal (no interventions in its world)"] = K.scores(x, clean["stage"], clean["below60"], clean["gfr"])
        rows[kind] = r

    for metric in ("below60", "stage", "p30"):
        print(f"\n{metric} (accuracy %, single visit, 1,500 patients per kind)")
        print(f"{'':45s}" + "".join(f"{k:>14s}" for k in K.KINDS))
        for name in rows["normal"]:
            print(f"{name:45s}" + "".join(f"{rows[k][name][metric]:14.1f}" for k in K.KINDS))
        gap = [rows[k]["aware doctor"][metric] - rows[k]["robust ideal"][metric] for k in K.KINDS]
        print(f"{'gap: aware doctor - robust ideal':45s}" + "".join(f"{g:14.1f}" for g in gap), f"  worst {max(gap):.1f}")

    out = ROOT / "results_kidney_attainability_single.json"
    json.dump({"params": p.__dict__, "rows": rows}, open(out, "w"), indent=1, default=float)
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
