"""The earlier recovery protocol (dose-point shifts and cue weights) on wrong CBNs from from_decisions.

    python paper/D_identifiability/cue_weight_readout.py "<variant>,<variant>" <tag>
"""
import sys, json, time, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import from_decisions as V2, wrong_networks as IC
from causal_worlds import time_of_day_world as w
from causal_worlds.ward_recovery import told_recovery as TR
w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
true_memo = root / ".cache/ident_memo/true_CBN.json"
scm = {k: v for k, v in json.loads(true_memo.read_text()).items() if k.startswith("scm ")}
out = {}
for v in sys.argv[1].split(","):
    memo = root / ".cache/ident_memo" / f"{v.replace(' ', '_')}.json"
    if not memo.exists():
        memo.write_text(json.dumps(scm))
    t = time.time()
    m = TR.measure(IC.reader(v), memo=str(memo))
    sc = TR.score(m)
    out[v] = {"flags": sc["edges into T recovered"], "clock noise": sc["clock noise recovered (h)"]}
    print(f"{v:28s} flags {out[v]['flags']}  clock noise read {out[v]['clock noise']}  ({time.time()-t:.0f} s)", flush=True)
json.dump(out, open(pathlib.Path(__file__).with_name(f"cue_weight_readout_{sys.argv[2]}.json"), "w"), indent=1)
