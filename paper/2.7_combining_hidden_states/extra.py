"""Post-hoc checks (not in the frozen plan): DAS k=16 seed robustness; distance between the direct combined-prompt representation and the arithmetic point."""
import json
from interchange import *
from transfer import domains
torch.set_num_threads(2)
out = {}
for which in ('ward', 'qwen'):
    Hs, decode, folder = reps(which)
    m, rows, data, folder = load(which); enc, dec = site_fns(which, m)
    combo_rows = [(p, s) for s in domains('pairs') for p in BASE]
    with torch.no_grad():
        inp = fields(combo_rows, 'cpu') if which == 'ward' else cached(folder, combo_rows, 'pairs')
        Hd = enc(inp).reshape(4, 7, -1)
    dist = {}
    for i, (sx, sy) in enumerate(domains('pairs')):
        ar = Hs[(sx, 0)] + Hs[(0, sy)] - Hs[(0, 0)]
        unit = (Hs[(sx, 0)] - Hs[(0, 0)]).norm(dim=-1).mean()
        q = decode(Hd[i]).reshape(7, 2, 6, 6).detach().numpy().astype(float)
        dist[f'{sx:+d}{sy:+d}'] = dict(direct_vs_arith=float((Hd[i] - ar).norm(dim=-1).mean() / unit),
                                     direct_gap_recomputed=score(q, (sx, sy))[0])
    out[which] = dict(distance=dist)
    if which == 'ward':
        seeds = {}
        for sd in (1, 2):
            W, loss, fit, n = fit_das(Hs, decode, Hs[(0, 0)].shape[1], 16, seed=sd)
            ev = evaluate(Hs, decode, W, 16)
            seeds[sd] = dict(fit=fit, passed=sum(v['passed'] for v in ev.values()), gaps={k: round(v['max_gap'], 2) for k, v in ev.items()})
        out[which]['das16_seeds'] = seeds
    print(which, json.dumps(out[which], default=float)[:900], flush=True)
json.dump(out, open('results_extra.json', 'w'), indent=1, default=float)
