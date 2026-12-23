"""One table for the dry run of the pre-registered criterion (criterion_on_exact_policies.py) on perfect agents: for the
true SCM's exact policy and each policy of a wrong network, whether the CBN counts as recovered and which criteria fail.

The verdict is recomputed from the saved readouts with the current tolerances of causal_worlds/ward_recovery/mix_criteria.py, so a
dry-run file written before the clock-noise band was narrowed (20 Dec 2026, before any verdict; see
paper/E_ward_recovery/PREREGISTRATION.md) is scored as the criterion now stands.

    python paper/D_identifiability/criterion_summary.py [result files]      # default: criterion_{true,A,B,C}.json
Writes criterion_summary.json.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_worlds.ward_recovery import mix_criteria as C                     # noqa: E402

STRUCTURE = ("body sources", "daylight moves the body")
OTHERS = ("R2 structure", "R4 closer to the truth than every planted error", "R5 calibration")

if __name__ == "__main__":
    files = sys.argv[1:] or [str(pathlib.Path(__file__).with_name(f"criterion_{t}.json")) for t in ("true", "A", "B", "C")]
    out = {}
    for f in files:
        for name, r in json.loads(pathlib.Path(f).read_text()).items():
            if not isinstance(r, dict) or "score" not in r:
                continue
            sc, p = r["score"], r["score"]["parameters"]
            cn = p["clock noise (h)"]
            ratio = cn["recovered"] / cn["SCM"]
            r3 = (1.0 / C.CLOCK_NOISE_RATIO + 1e-9 < ratio < C.CLOCK_NOISE_RATIO - 1e-9) and all(
                v["within tolerance"] for k, v in p.items() if k not in STRUCTURE + ("clock noise (h)",))
            fails = sorted([k.split()[0] for k in OTHERS if not sc[k]] + ([] if r3 else ["R3"]))
            out[name] = {"CBN recovered": not fails, "fails": fails, "clock noise read (h)": cn["recovered"],
                         "edges and weights run": "note" not in r.get("edges and weights", {})}
            print(f"{name:30s} recovered {str(not fails):5s} fails {fails}")
    pathlib.Path(__file__).with_name("criterion_summary.json").write_text(json.dumps(out, indent=1))
