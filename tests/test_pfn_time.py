import math
import os

import numpy as np
import torch

from causal_worlds.pfn_time import (default_cfg, exact_gauss, sample_tasks, theory_crossover, theory_gaps,
                                    train_and_eval)

TINY = dict(K=8, d_model=32, n_layers=1, n_heads=2, ff=64, M=3, batch=16, steps=12, warmup=2, log_every=4,
            n_eval=4, eval_samples=4, eval_batch=4)


def test_crossover_theory():
    assert abs(theory_crossover(2) - 1.0) < 1e-6          # sigma = tau for two events
    assert abs(theory_crossover(8) - 1.30) < 0.01          # rises with chain length ...
    assert 1.39 < theory_crossover(200) < math.sqrt(2)     # ... towards sqrt 2


def test_exact_posterior_matches_theory():
    cfg = default_cfg(K=4)
    g = torch.Generator().manual_seed(0)
    for N, anchor in [(2, "none"), (5, "none"), (5, "last")]:
        b = sample_tasks(64, N, "gauss", anchor, cfg, g, "cpu")
        _, tcc, tcd = exact_gauss(b)
        for i in range(5):
            ratio = float(b["sig_a"][i] / b["tau"][i])
            c, d = theory_gaps(N, float(b["r"][i]), anchor, ratio)
            assert abs(c[0] - float(tcc[i])) < 1e-3 and abs(d[0] - float(tcd[i])) < 1e-3


def test_resume_is_exact(tmp_path):
    cfg = default_cfg(**TINY)
    a, b = os.path.join(tmp_path, "a"), os.path.join(tmp_path, "b")
    train_and_eval(cfg, 0, a, log=lambda s: None)
    cfg_b = default_cfg(**TINY, ckpt_every_steps=5)
    assert train_and_eval(cfg_b, 0, b, log=lambda s: None, stop_after_steps=7) == {"stopped_at": 7}
    train_and_eval(cfg_b, 0, b, log=lambda s: None)          # resumes from step 5, as after a crash
    pa = torch.load(os.path.join(a, "ckpt.pt"), weights_only=False)["model"]
    pb = torch.load(os.path.join(b, "ckpt.pt"), weights_only=False)["model"]
    assert max(float((pa[k] - pb[k]).abs().max()) for k in pa) == 0.0
    ea, eb = np.load(os.path.join(a, "eval.npz")), np.load(os.path.join(b, "eval.npz"))
    assert np.array_equal(ea["nll_joint"], eb["nll_joint"])
