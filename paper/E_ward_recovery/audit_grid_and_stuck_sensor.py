"""The first and third problems found by the audit in Appendix E, measured. (1) the 5-minute grid with window endpoints counted; (2) stuck-at interventions told
with 0 < q < 1 give the realised branch a density of 1. Effect on the told reader and on the recovered agents' gate."""
import pathlib, sys, json, numpy as np, torch
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[2]), str(pathlib.Path(__file__).resolve().parent)]
CKPT = pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / "appendix_E"
from causal_worlds import time_of_day_world as w, time_of_day_pfn as P
from causal_worlds.ward_recovery import mix_eval as E, mix_recovery as MR, told_family as TF, mix_family as MF
w.set_world(3, history=(12, 9, 6, 3, 2, 1, 0)); P.RICH, P.DOMAIN_DIM = True, TF.DIM; MR.use_domains("v3")
torch.set_num_threads(2)
import score_agent as V
orig_ll = TF.loglik

def fixed_ll(x, sigma, realised):          # issue 2: a realised stuck cue must read exactly its constant
    ll = orig_ll(x, sigma, realised)
    for (node, q, a, b), r in zip(sigma, realised):
        if r and a == 0.0 and (node in TF.CLOCKS or node in TF.LEVELS):
            if node in TF.CLOCKS:
                y = x["clocks"][..., TF.CLOCKS.index(node)]; target = b % 24.0
            else:
                y = x[{"light": "light", "cortisol": "cort", "temperature": "temp"}[node]]; target = b
            ok = np.all(np.isnan(y) | (np.abs(y - target) < 1e-6), axis=-1)
            ll = np.where(ok[:, None], ll, -np.inf)
    return ll

def set_grid(fine):                          # issue 1: 1-minute grid at minute midpoints
    g = (np.arange(288) + 0.5) / 12.0 if fine else np.arange(288) / 12.0     # 5-min cells at their midpoints
    w.GRID = g; w._TG = g[None, :, None] - w.LAG[None, None]
    E.WIN = w.in_window(g).astype(float)

if __name__ == "__main__":
    # 1. prior-only check (34.375 against 35.788)
    for fine in (False, True):
        set_grid(fine); print("grid", "1-min midpoints" if fine else "5-min", "P(in window) under the prior:",
                              round(100 * float((w.prior_density() * w.in_window(w.GRID)).sum() / w.prior_density().sum()), 3))
    set_grid(False)
    # 2. how often training records carry a stuck intervention told with 0 < q < 1
    rng = np.random.default_rng(3); n = 0; hit = 0
    for _ in range(50000):
        s = MF.draw_sigma_focus3(rng); n += 1
        hit += any(a == 0.0 and 0 < q < 1 and (node in TF.CLOCKS or node in TF.LEVELS) for node, q, a, b in s)
    print(f"training draws with a stuck intervention told with 0<q<1: {100*hit/n:.2f}%")
    # 3. gate: reader variants and the two recovered agents
    agents = {"4242": P.decide_records(V.load(CKPT / "posterior_4242/state.pt"), 1, "cpu"),
              "4243": P.decide_records(V.load(CKPT / "posterior_4243/state.pt"), 1, "cpu")}
    rng = np.random.default_rng(7794); out = {}
    for name, draw in E.gate_domains().items():
        sigs = [draw(rng) for _ in range(1000 // 8)]
        x = E._records(sigs, rng); truth = w.in_window(x["T"])
        row = {}
        for label, fine, fix in (("as used", False, False), ("stuck fixed", False, True), ("both fixed", True, True)):
            set_grid(fine); TF.loglik = fixed_ll if fix else orig_ll
            row[label] = round(float(100 * np.mean(E.reader_decisions(x, sigs) != truth)), 2)
        set_grid(False); TF.loglik = orig_ll
        for k, d in agents.items():
            row[f"agent {k}"] = round(float(100 * np.mean(np.asarray(d(x), bool) != truth)), 2)
        out[name] = row
    json.dump(out, open(pathlib.Path(__file__).with_suffix(".json"), "w"), indent=1)
    diff = {k: v for k, v in out.items() if abs(v["both fixed"] - v["as used"]) >= 0.3}
    print("gate domains where fixing both changes the reader's error by 0.3 points or more:", len(diff), "of", len(out))
    for k, v in diff.items(): print("  ", k, v)
    for k in agents:
        gaps = {d: v[f"agent {k}"] - v["both fixed"] for d, v in out.items()}
        worst = max(gaps.items(), key=lambda kv: kv[1])
        print(f"agent {k}: worst gap to the corrected reader {worst[1]:+.2f} points ({worst[0]}); passes the gate: {worst[1] < 3}")
