"""Reference tables for the time-of-day LLM experiment, from the ideal doctors and simple rules alone (CPU, no model).

    python examples/tod_reference_tables.py [--balanced] [--n 1500] [--probe-n 1000]

Writes, under results/tables/:
    time_of_day_preflight{_balanced}.csv         error (%) of every comparison agent in every test ward
    time_of_day_probe_references{_balanced}.csv  follow rate at +-3 h of every comparison agent, probe by probe

--balanced uses the ideal doctors matched to balanced training draws (half the snapshots inside a dose window),
which is how the LLM agents are trained since the first pilot (see docs/tod_llm_predictions.md).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # run from anywhere: find causal_worlds
from causal_worlds import time_of_day_llm as L
from causal_worlds import time_of_day_world as w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--probe-n", type=int, default=1000)
    a = ap.parse_args()
    tag = "_balanced" if a.balanced else ""
    os.makedirs("results/tables", exist_ok=True)

    err = pd.DataFrame(w.error_table(a.n, 0, balanced=a.balanced)).T.round(1)
    err.to_csv(f"results/tables/time_of_day_preflight{tag}.csv")
    print(err.to_string())

    x = w.sample(a.probe_n, w.TEST_REGIMES[0], np.random.default_rng(777))
    comp = L.comparisons(a.balanced)
    res = {k: {p: L.follow_rates(f, x, p) for p in L.PROBES} for k, f in comp.items()}
    ref = pd.DataFrame(L.summarise_probe(res)).round(2)
    ref.to_csv(f"results/tables/time_of_day_probe_references{tag}.csv")
    print(ref.to_string())


if __name__ == "__main__":
    main()
