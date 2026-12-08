"""End-to-end LLM path on a tiny random Qwen2-architecture model (CPU, offline): the package's run_arm gives the
same result.json as reference/pilot.py's run_arm for SFT and both GRPO modes. Needs torch, transformers, peft."""
import copy
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
sys.path.insert(0, HERE)
import pilot as P  # noqa: E402
from tiny_model import build_tiny_model  # noqa: E402

from causal_worlds.experiment import SMOKE_OPTS, run_arm  # noqa: E402

BASE = dict(SMOKE_OPTS, episodes_per_shift=6, eval_episodes=10, bank_per_shift=3, micro_batch=16, grpo_iters=2,
            grpo_contexts=4, grpo_group=3, grpo_samples=4, grpo_micro_batch=8, goal=True, seed=0)
CASES = {
    "sft_partial": ("partial", {}),
    "sft_control": ("control", {}),
    "grpo_trajectory": ("grpo", {"grpo_reward": "noiseless", "grpo_explore": 0.1, "grpo_entropy": 0.01}),
    # the certified recipe, with the wall-clock learning-rate decay off (that decay is not reproducible by design)
    "grpo_per_state": ("grpo", {"warmup": 40, "grpo_mode": "per_state", "grpo_entropy": 0.01, "grpo_reward": "noiseless"}),
}


def _strip(r):
    r = copy.deepcopy(r)
    for k in ("seconds_total", "seconds_train", "est_gpu_cost_usd", "world", "opts", "train_loss_first50",
              "train_loss_last50", "cbn_recovery"):
        r.pop(k, None)
    return json.loads(json.dumps(r, default=float))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return build_tiny_model(str(tmp_path_factory.mktemp("tiny") / "qwen"))


@pytest.mark.parametrize("case", list(CASES))
def test_run_arm_matches_pilot(case, tiny, tmp_path):
    arm, extra = CASES[case]
    opts = dict(BASE, **extra)
    rp = P.run_arm(arm, tiny, dict(opts), str(tmp_path / "p"), device="cpu", gpu_type="cpu", log=lambda s: None)
    rm = run_arm(arm, tiny, dict(opts), str(tmp_path / "m"), device="cpu", gpu_type="cpu", log=lambda s: None)
    assert _strip(rp) == _strip(rm)
    bp, bm = np.load(tmp_path / "p" / "bank.npz"), np.load(tmp_path / "m" / "bank.npz")
    assert np.array_equal(bp["logits"], bm["logits"]) and np.array_equal(bp["h"], bm["h"])
    np.testing.assert_allclose(np.load(tmp_path / "p" / "train_curve.npy"), np.load(tmp_path / "m" / "train_curve.npy"),
                               rtol=1e-12, atol=1e-12)


def test_eval_only_with_cbn_recovery(tiny, tmp_path):
    """Train an adapter, then reload it with eval_only and run the black-box CBN recovery on it."""
    opts = dict(BASE, recover_cbn=False)
    run_arm("partial", tiny, dict(opts), str(tmp_path / "train"), device="cpu", gpu_type="cpu", log=lambda s: None)
    ev = dict(opts, eval_only=True, init_adapter=str(tmp_path / "train" / "adapter"), recover_cbn=True,
              recover_seeds=2, recover_grid=6, recover_refine=2)
    r = run_arm("partial", tiny, ev, str(tmp_path / "eval"), device="cpu", gpu_type="cpu", log=lambda s: None)
    c = r["cbn_recovery"]
    assert set(c) >= {"implied_mechanism", "SHD", "parents_hat", "param_l2_error", "gamma_hat"}
    assert r["train_loss_first50"] is None          # nothing was trained in the eval-only run
