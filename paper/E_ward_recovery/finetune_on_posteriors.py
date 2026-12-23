"""Appendix E: fine-tune the ward agent on the exact posterior over the hour instead of one drawn time (CPU).
    python paper/E_ward_recovery/finetune_on_posteriors.py soft 3000 OUT_FOLDER        # "hard": the drawn-time control
Same starting weights, family, optimiser and number of records for both; only the target differs."""
import pathlib, sys, os, time, math, json, numpy as np, torch
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]), str(pathlib.Path(__file__).resolve().parent)]
CKPT = pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / "appendix_E"
from causal_worlds import time_of_day_world as w, time_of_day_pfn as P
from causal_worlds.ward_recovery import mix_family as MF, told_family as TF
w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0)); P.RICH, P.DOMAIN_DIM = True, TF.DIM
import score_agent as V
from soft_targets import record_posteriors

MODE, STEPS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]     # "soft" or "hard"
B, PER, LR, WARM = 512, 16, 1e-4, 100
os.makedirs(OUT, exist_ok=True)

class Batches(torch.utils.data.IterableDataset):
    def __iter__(self):
        i = 0
        while True:
            rng = np.random.default_rng([int(os.environ.get("PILOT_SEED", 4242)), i]); i += 1
            xs, posts = [], []
            for _ in range(B // PER):
                s = MF.draw_sigma_focus3(rng)
                x = w.sample(PER, w.Regime("normal"), rng); x, _ = MF.apply_per_record(x, s, rng)
                x["domain"] = np.tile(TF.encode(s), (PER, 1))
                if MODE == "soft":
                    posts.append(record_posteriors(x, s))
                xs.append(x)
            x = {k: np.concatenate([a[k] for a in xs]) for k in xs[0]}
            X = P.features(x)[:, None].astype(np.float32)
            y = (np.floor(x["T"] * 12).astype(np.int64) % len(w.GRID))[:, None]
            post = np.concatenate(posts)[:, None].astype(np.float32) if posts else np.zeros((1,), np.float32)
            yield torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(post)

torch.set_num_threads(1)
model = V.load(CKPT / "drawn_H100/state.pt"); model.train()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
win = torch.tensor(P.IN_WIN)
loader = torch.utils.data.DataLoader(Batches(), batch_size=None, num_workers=1, persistent_workers=True, prefetch_factor=4)
t0, curve = time.time(), []
for step, (X, y, post) in enumerate(loader):
    if step >= STEPS:
        break
    lr = LR * min(1.0, (step + 1) / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))
    for g in opt.param_groups:
        g["lr"] = lr
    logits = model(X).float()
    lsm = torch.log_softmax(logits, -1)
    p_in = (lsm.exp() * win).sum(-1).clamp(1e-6, 1 - 1e-6)
    if MODE == "soft":
        loss = -(post * lsm).sum(-1).mean() + torch.nn.functional.binary_cross_entropy(p_in, (post * win).sum(-1).clamp(0, 1))
    else:
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) + \
            torch.nn.functional.binary_cross_entropy(p_in, win[y])
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if (step + 1) % 100 == 0:
        curve.append([step + 1, round(loss.item(), 4), round((time.time() - t0) / 60, 2)])
        print(f"{MODE} step {step+1} loss {loss.item():.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    if (step + 1) % 500 == 0 or step + 1 == STEPS:
        torch.save({"model": model.state_dict(), "opts": {"heads": 8, "mode": MODE, "steps": step + 1}, "curve": curve},
                   os.path.join(OUT, "state.pt"))
print(f"done {MODE}: {STEPS} steps, {STEPS*B} records, {(time.time()-t0)/60:.1f} min", flush=True)
