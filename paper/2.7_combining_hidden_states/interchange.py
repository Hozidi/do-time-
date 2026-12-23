"""Interchange interventions (PLAN_interchange.md). Frozen agents; only the alignment subspace is fitted, on familiar targets."""
import json, itertools, sys
from common import *
from interface import BASE
import hashlib
assert hashlib.sha256(open('PLAN_interchange.md', 'rb').read()).hexdigest() == open('PLAN_interchange.sha256').read().split()[0]

F = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
COMBOS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
familiar = lambda s: s[0] == 0 or s[1] == 0
TRUTH = {s: torch.tensor(truth_scores(s).reshape(7, 72), dtype=torch.float32) for s in F + COMBOS}

def reps(which):
    m, rows, data, folder = load(which)
    enc, dec = site_fns(which, m)
    idx = {s: [rows.index((p, s)) for p in BASE] for s in F}
    with torch.no_grad():
        H = enc(data)
    Hs = {s: H[idx[s]] for s in F}                      # (7, d) per shift
    X0 = data[idx[(0, 0)]] if which == 'ward' else None  # raw field 0 for WardPFN head (question only)
    def decode(h):                                      # h: (..., 7, d) -> (..., 7, 72) joint
        lead = h.shape[:-2]; hh = h.reshape(-1, h.shape[-1])
        if which == 'ward':
            n = hh.shape[0] // 7
            xx = X0.repeat(n, 1, 1)
            lg = dec(hh, xx)
        else:
            lg = dec(hh, None)
        return lg.softmax(-1).reshape(*lead, 7, 72)
    return Hs, decode, folder

def patch(hb, W, hx=None, hy=None, k=None):
    out = hb.clone()
    if hx is not None:
        Wx = W[:, :k]; out = out + (hx - hb) @ Wx @ Wx.T
    if hy is not None:
        Wy = W[:, k:2 * k]; out = out + (hy - hb) @ Wy @ Wy.T
    return out

def train_pairs():
    P = []
    for b, s in itertools.product(F, F):
        if familiar((s[0], b[1])): P.append(('x', b, s, None, (s[0], b[1])))
        if familiar((b[0], s[1])): P.append(('y', b, None, s, (b[0], s[1])))
    for b, s1, s2 in itertools.product(F, F, F):
        if familiar((s1[0], s2[1])): P.append(('xy', b, s1, s2, (s1[0], s2[1])))
    return P

def evaluate(Hs, decode, W, k):
    res = {}
    for sx, sy in COMBOS:
        tests = {'T1': patch(Hs[(0, sy)], W, hx=Hs[(sx, 0)], k=k),
                 'T2': patch(Hs[(sx, 0)], W, hy=Hs[(0, sy)], k=k),
                 'T3': patch(Hs[(0, 0)], W, hx=Hs[(sx, 0)], hy=Hs[(0, sy)], k=k)}
        for name, h in tests.items():
            with torch.no_grad():
                q = decode(h).reshape(7, 2, 6, 6).numpy().astype(float)
            g, _, agent, bayes = score(q, (sx, sy))
            res[f'{name} {sx:+d}{sy:+d}'] = dict(max_gap=g, mean_err=agent, bayes=bayes, passed=g < 3)
    return res

def fit_das(Hs, decode, d, k, seed=0, steps=600):
    g = torch.Generator().manual_seed(seed)
    A = torch.nn.Parameter(torch.randn(d, 2 * k, generator=g) / d ** .5)
    opt = torch.optim.Adam([A], lr=0.01)
    P = train_pairs()
    zero = torch.zeros_like(Hs[(0, 0)])
    HB = torch.stack([Hs[b] for _, b, _, _, _ in P])
    HX = torch.stack([Hs[s1] if s1 else Hs[b] for _, b, s1, _, _ in P])
    HY = torch.stack([Hs[s2] if s2 else Hs[b] for _, b, _, s2, _ in P])
    T = torch.stack([TRUTH[t] for *_, t in P])
    for step in range(steps):
        W, _ = torch.linalg.qr(A)
        Wx, Wy = W[:, :k], W[:, k:2 * k]
        h = HB + (HX - HB) @ Wx @ Wx.T + (HY - HB) @ Wy @ Wy.T
        q = decode(h).clamp_min(1e-12)
        loss = -(T * q.log()).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    W, _ = torch.linalg.qr(A.detach())
    Wx, Wy = W[:, :k], W[:, k:2 * k]
    with torch.no_grad():
        h = HB + (HX - HB) @ Wx @ Wx.T + (HY - HB) @ Wy @ Wy.T
        q = decode(h).numpy().astype(float)
    worst = max(score(q[i].reshape(7, 2, 6, 6), P[i][-1])[0] for i in range(len(P)))
    return W, float(loss), worst, len(P)

if __name__ == '__main__':
    torch.set_num_threads(2); torch.manual_seed(0)
    out = {}
    for which in ('ward', 'qwen'):
        Hs, decode, folder = reps(which)
        d = Hs[(0, 0)].shape[1]
        r = {}
        # controls: no patch, and the agent's own combined prompt
        pairs = json.load(open(folder / 'job' / 'pairs.json'))
        r['own_prompt'] = {str(tuple(x['shift'])): round(x['max_gap_pp'], 2) for x in pairs['rows']}
        r['no_patch'] = {f'{sx:+d}{sy:+d}': score(decode(Hs[(0, sy)]).reshape(7, 2, 6, 6).numpy().astype(float), (sx, sy))[0]
                         for sx, sy in COMBOS}
        # Method A: arithmetic
        A = {}
        for sx, sy in COMBOS:
            h = Hs[(sx, 0)] + Hs[(0, sy)] - Hs[(0, 0)]
            with torch.no_grad():
                q = decode(h).reshape(7, 2, 6, 6).numpy().astype(float)
            g, gaps, agent, bayes = score(q, (sx, sy))
            A[f'{sx:+d}{sy:+d}'] = dict(max_gap=g, mean_err=agent, bayes=bayes, passed=g < 3)
        r['arithmetic'] = A
        # Method B: DAS, k = 4 primary, 1 and 16 secondary; random-subspace controls
        r['das'] = {}
        for k in (4, 1, 16):
            W, loss, fitgap, npairs = fit_das(Hs, decode, d, k)
            ev = evaluate(Hs, decode, W, k)
            rand = []
            for j in range(20):
                Wr, _ = torch.linalg.qr(torch.randn(d, 2 * k, generator=torch.Generator().manual_seed(100 + j)))
                rand.append(evaluate(Hs, decode, Wr, k))
            r['das'][k] = dict(train_loss=loss, familiar_worst_gap=fitgap, n_train_pairs=npairs,
                               heldout=ev, heldout_passed=sum(v['passed'] for v in ev.values()),
                               random_passed_mean=float(np.mean([sum(v['passed'] for v in e.values()) for e in rand])),
                               random_passed_max=int(max(sum(v['passed'] for v in e.values()) for e in rand)),
                               random_gap_median=float(np.median([v['max_gap'] for e in rand for v in e.values()])))
            print(which, 'k', k, 'familiar worst gap', round(fitgap, 2), 'held-out passed', r['das'][k]['heldout_passed'], '/12',
                  'random mean passed', r['das'][k]['random_passed_mean'], flush=True)
        out[which] = r
        print(which, 'arithmetic', {k: round(v['max_gap'], 1) for k, v in A.items()}, 'no patch', {k: round(v, 1) for k, v in r['no_patch'].items()}, flush=True)
    json.dump(out, open('results_interchange.json', 'w'), indent=1, default=float)
