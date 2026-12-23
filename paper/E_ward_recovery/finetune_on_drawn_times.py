"""CPU only, free: fine-tune a told WardPFN on the mixture family (causal_worlds/ward_recovery/mix_family.py), one record at a time,
512 records a step, for a fixed number of minutes. Checkpoints every 3 minutes and resumes from them. The held-out
interventions (shifts of 4 to 6 h, two sources together) are never drawn.

    python paper/E_ward_recovery/finetune_on_drawn_times.py <told state.pt> <out dir> [minutes] [threads] [peak lr]
"""
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from causal_worlds.ward_recovery import told_family as TF                     # noqa: E402
from causal_worlds import time_of_day_pfn as P                  # noqa: E402
from causal_worlds import time_of_day_world as w                # noqa: E402

if __name__ == "__main__":
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0))
    P.RICH, P.DOMAIN_DIM = True, TF.DIM
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "state.pt"
    model = P.build_model()
    st = torch.load(ck if ck.exists() else src, weights_only=False, map_location="cpu")
    model.load_state_dict(st["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.0)
    step, spent = (st.get("ft_step", 0), st.get("ft_minutes", 0.0)) if ck.exists() else (0, 0.0)
    if ck.exists() and "ft_opt" in st:
        opt.load_state_dict(st["ft_opt"])
    print(f"start at fine-tune step {step}, {spent:.1f} min already spent", flush=True)
    model.train()
    t0, t_ck = time.time(), time.time()
    peak = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-4
    floor_ = peak / 10
    while True:
        el = spent + (time.time() - t0) / 60
        if el > minutes:
            break
        prog = el / minutes
        lr = peak * min(1.0, (step + 1) / 50) * (floor_ / peak + (1 - floor_ / peak) * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        rng = np.random.default_rng([2000, step])
        X, T = P.draw_wards(512, 1, True, rng, family="told_mix")
        y = torch.tensor(np.floor(T * 12).astype(np.int64) % len(w.GRID))     # the same slots as train_pfn
        logits = model(torch.tensor(X))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            print(f"  step {step}  loss {loss.item():.3f}  lr {lr:.1e}  ({el:.1f} min)", flush=True)
        if time.time() - t_ck > 180:
            torch.save({"model": model.state_dict(), "ft_opt": opt.state_dict(), "ft_step": step,
                        "ft_minutes": spent + (time.time() - t0) / 60}, ck)
            t_ck = time.time()
    torch.save({"model": model.state_dict(), "ft_opt": opt.state_dict(), "ft_step": step,
                "ft_minutes": spent + (time.time() - t0) / 60}, ck)
    print(f"done: {step} fine-tune steps, saved {ck}", flush=True)
