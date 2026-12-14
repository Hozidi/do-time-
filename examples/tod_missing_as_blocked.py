"""
A missing sensor read as an intervention, do(window = dark): the robust WardPFN of run 20261213-015829-tod-pfn is
re-read on its two no-window test wards with the missing window encoded as a blocked one (light near 0, the
"recorded" flag on), on exactly the records of the original table (w.sample with seed 0, every test ward in order,
wards of 25 records). Blocked windows are in the training family, missing ones are not, so the prediction is that
the error falls towards the blocked-window ward's (1.8 %) when the server is right, and stays high when it is not.

    modal volume get lcw-results tod_pfn/20261213-015829-tod-pfn/robust/state.pt results/
    python examples/tod_missing_as_blocked.py results/state.pt

Free: CPU only, about a minute.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causal_worlds import time_of_day_pfn as P
from causal_worlds import time_of_day_world as w


def main(path: str, n: int = 500, seed: int = 0, k: int = 25) -> None:
    w.set_world(2)
    model = P.build_model()
    model.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["model"])
    model.eval()
    decide = P.decide_records(model, k, "cpu")
    rng = np.random.default_rng(seed)                 # the same stream as P.evaluate_pfn(model, 25, ..., 500, 0)
    fill = np.random.default_rng(seed + 1)            # a separate stream for the blocked readings
    print(f"{'ward':42s} {'as missing':>10s} {'as blocked':>10s} {'vote':>6s}")
    for reg in w.TEST_REGIMES:
        x = w.sample(n, reg, rng)
        if reg.window != "missing" and reg.name != "window sensor blocked":
            continue
        truth = w.in_window(x["T"])
        err = lambda y: 100.0 * float(np.mean(decide(y) != truth))
        vote = 100.0 * float(np.mean(w.majority_vote(x) != truth))
        if reg.window == "missing":
            y = dict(x, light=fill.normal(0.0, w.SD_BLOCKED, x["light"].shape))
            print(f"{reg.name:42s} {err(x):10.1f} {err(y):10.1f} {vote:6.1f}")
        else:
            print(f"{reg.name:42s} {'':10s} {err(x):10.1f} {vote:6.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/state.pt")
