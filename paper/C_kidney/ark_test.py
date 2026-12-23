"""
The pre-registered test on real patients: ARK (2,578 adults in Malawi, Uganda and South Africa with measured GFR).

Nothing here is fitted to ARK. Every reader comes from the literature (CKD-EPI) or from the synthetic world
(kidney_world.py, calibrated to CKD-EPI's published accuracy in US and European cohorts). Predictions were written
in predictions_written_before_the_test.md before this was run.

The data are not in this repository. Download them from the ARK consortium and pass the folder:

    git clone https://github.com/ARKconsortium/iohexol_mGFR_eGFR
    python paper/C_kidney/ark_test.py iohexol_mGFR_eGFR          # needs pandas; a few seconds

Steps: (1) measured GFR from the iohexol samples with ARK's own method, checked against ARK's output file;
(2) the primary test on the participants with both creatinine and cystatin C; (3) the exploratory reader that was
added after the test. Writes ark_test.json (summary numbers only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from causal_worlds import kidney_world as KW


def measured_gfr(d: pd.DataFrame) -> np.ndarray:
    """ARK's method (ARKprog_final.sas): iohexol clearance from the slope of log concentration over samples 2 to 4,
    scaled to 1.73 m2 and corrected with Brochner-Mortensen."""
    T = d[["t2", "t3", "t4"]].to_numpy(float)
    C = np.log(d[["t2_iohexol", "t3_iohexol", "t4_iohexol"]].to_numpy(float))
    tm, cm = T.mean(1, keepdims=True), C.mean(1, keepdims=True)
    lrate = ((T - tm) * (C - cm)).sum(1) / ((T - tm) ** 2).sum(1)     # least-squares slope of log concentration
    lconst = cm[:, 0] - lrate * tm[:, 0]                              # its intercept
    dose = 755 * d["ioh_weight"].to_numpy(float) / 1.406             # iohexol dose given
    Vd = dose / np.exp(lconst)                                       # volume of distribution
    si = -lrate * Vd * 1000                                          # slope-intercept clearance
    bsa = KW.bsa(d["weight"].to_numpy(float), d["height"].to_numpy(float))
    x = si * 1.73 / bsa
    return 0.990778 * x - 0.001218 * x ** 2                          # Brochner-Mortensen correction


def main(ark_dir: str):
    ark = Path(ark_dir)
    d = pd.read_csv(ark / "arkinput_final.csv")
    d["mGFR"] = measured_gfr(d)
    o = pd.read_sas(ark / "arkoutput.sas7bdat")
    o["idno"] = o["idno"].astype(int)
    m = d.merge(o[["idno", "GFR_BM"]], on="idno", how="left")
    print(f"{len(d)} participants; largest difference from ARK's own measured GFR: "
          f"{float((m['mGFR'] - m['GFR_BM']).abs().max()):.6f}")

    p = KW.calibrate(np.random.default_rng(0), n=8000)
    x_all = dict(scr=d["creat"].to_numpy(float) / 88.4,              # creatinine: umol/L to mg/dL
                 scys=d["cystatin"].to_numpy(float), age=d["age"].to_numpy(float),
                 female=(d["sex"] == "Female").to_numpy(), weight=d["weight"].to_numpy(float),
                 height=d["height"].to_numpy(float), gfr=d["mGFR"].to_numpy(float))
    both = ~np.isnan(x_all["scys"])
    x = {k: v[both] for k, v in x_all.items()}
    g = x_all["gfr"]
    print(f"measured GFR: median {np.median(g):.0f}, below 60 {100 * np.mean(g < 60):.1f} %, "
          f"above 130 {100 * np.mean(g > 130):.1f} %; primary sample {both.sum()} with both markers")

    res = {}
    for name, e in (("CKD-EPI 2021 creatinine", KW.egfr_cr(x["scr"], x["age"], x["female"])),
                    ("CKD-EPI 2021 creatinine + cystatin C", KW.egfr_crcys(x["scr"], x["scys"], x["age"], x["female"])),
                    ("CKD-EPI 2012 cystatin C", KW.egfr_cys(x["scys"], x["age"], x["female"]))):
        res[name] = KW.scores(x, KW.stage(e), e < 60, e)
    for name, uw in (("synthetic-world Bayes reader, with body size", True),
                     ("synthetic-world Bayes reader, without body size", False)):
        r = KW.read(KW.posterior(x, list(KW.KINDS), KW.PRIOR, p=p, use_weight=uw))
        res[name] = KW.scores(x, r["stage"], r["below60"], r["gfr"])
    e = KW.egfr_cr(x_all["scr"], x_all["age"], x_all["female"])
    allres = {"CKD-EPI 2021 creatinine (all)": KW.scores(x_all, KW.stage(e), e < 60, e)}

    # Added after the test, so labelled exploratory: the same reader with no interventions in its world.
    ex = {}
    for uw, tag in ((True, "with body size"), (False, "without body size")):
        r = KW.read(KW.posterior(x, ["normal"], None, p=p, use_weight=uw))
        ex[f"EXPLORATORY clean-world Bayes reader (no interventions), {tag}"] = \
            KW.scores(x, r["stage"], r["below60"], r["gfr"])

    print(f"\n{'':78s}{'P30':>7s}{'bias':>8s}{'stage':>8s}{'<60':>8s}")
    for k, v in {**res, **ex}.items():
        print(f"{k:78s}{v['p30']:7.1f}{v['bias']:+8.1f}{v['stage']:8.1f}{v['below60']:8.1f}")
    json.dump({"n_all": int(len(d)), "n_both": int(both.sum()), "primary": res, "all_creatinine": allres,
               "exploratory_after_the_test": ex},
              open(HERE / "ark_test.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "iohexol_mGFR_eGFR")
