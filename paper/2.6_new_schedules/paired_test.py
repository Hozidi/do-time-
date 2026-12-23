"""Section 2.6: the paired test across four schedules, on eight frozen models (10 seconds on a laptop).

Takes 5,000 fresh records. In one copy only the server moves three hours; in the other everything does. A pair counts
as correct only if both decisions are right. Compares the result with paired_test_counts.csv."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from causal_worlds import time_of_day_pfn as pfn, time_of_day_world as world
from causal_worlds.interventions import intervene

LAGS = (12, 9, 6, 3, 2, 1, 0)
MODELS = ("sources", "sources_seed1", "sources_seed2", "breaks_from_1_hour",
          "breaks_from_1_hour_seed1", "breaks_from_1_hour_seed2",
          "independent_faults", "present_round_only")
N, SEED, WARD = 5000, 82026, 25


def evaluate(name):
    start = 1 if name.startswith("breaks") else 2
    world.set_world(3, server_min=start, history=LAGS)
    x = world.sample(N, world.TEST_REGIMES[0], np.random.default_rng(SEED))
    if name == "present_round_only":
        # Crop all original sensor errors together with the final round.
        for key in ("clocks", "light", "cort", "temp"):
            x[key] = x[key][:, -1:].copy()
        world.set_world(3, server_min=start, history=(0,))

    path = ROOT / "checkpoints" / "any_source_can_shift" / name / "state.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}. The saved counts are in paired_test_counts.csv.")
    model = pfn.build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    model.eval()

    @torch.inference_mode()
    def predict(record):
        data = torch.tensor(pfn.features(record).reshape(-1, WARD, pfn.n_features()))
        return model(data).softmax(-1).reshape(N, len(world.GRID)).numpy()

    offset = intervene(x, "clocks", [0, 1, 2, 3], 3.0)
    later = intervene(intervene(offset, "light", None, 3.0), "body", None, 3.0)
    a, b = predict(offset), predict(later)
    for task, decide in pfn.TASKS.items():
        original = decide(x["T"])
        advanced = decide((x["T"] + 3.0) % 24.0)
        eligible = original != advanced
        masks = np.stack([decide(world.GRID), decide(world.GRID + 1/24)], axis=1).astype("f")
        both = ((a @ masks > 0.5) == original[:, None]) & ((b @ masks > 0.5) == advanced[:, None])
        left, centre = both[eligible].sum(axis=0)
        yield name, task, int(eligible.sum()), int(left), int(centre)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with (HERE / "paired_test_counts.csv").open(newline="") as f:
        expected = list(csv.reader(f))[1:]
    actual = [[str(x) for x in row] for name in MODELS for row in evaluate(name)]
    if actual != expected:
        for row in actual:
            if row not in expected:
                print("New counts", row)
        raise SystemExit("Counts differ. Check the checkpoint files and numeric environment.")
    print(f"{len(actual)} model and schedule rows matched under both scoring conventions.")
