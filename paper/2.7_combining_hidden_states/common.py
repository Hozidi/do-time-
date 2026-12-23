"""Shared loading for the interchange-intervention study. Reads the two frozen agents of Section 2.7; trains nothing in them."""
import os, sys, hashlib
from pathlib import Path
ROOT_ = Path(__file__).resolve().parents[2]
SRC = ROOT_ / 'paper' / '2.7_network_recovery'             # the code of the two agents
CKPT = ROOT_ / 'checkpoints' / 'two_clocks'                # their weights (not in git; see checkpoints/README.md)
sys.path.insert(0, str(SRC))
import numpy as np, torch
from interface import BASE, SEEN, PIN, digest, ROOT
from agents import WardPFN, QwenAdapter, fields, masks, design
from gate import truth_scores, actions, risks

def cached(folder, rows, name):
    items = []
    for i in range(0, len(rows), 20):
        key = hashlib.sha256(str((digest(ROOT / 'SOURCE.sha256'), PIN, name, rows[i:i + 20])).encode()).hexdigest()
        st = torch.load(folder / 'frozen' / (key + '.pt'), map_location='cpu', weights_only=True)
        assert st['key'] == key
        items.append(st)
    return tuple(torch.cat([it[k] for it in items]) for k in ('hidden', 'residual'))

def load(which):
    folder = CKPT / which
    st = torch.load(folder / 'job' / 'train.pt', map_location='cpu', weights_only=True)
    assert st['step'] == 2400 and st['transition'].numel() == 0
    rows = design()
    if which == 'ward':
        data = fields(rows, 'cpu'); m = WardPFN()
    else:
        data = cached(folder, rows, 'train'); net = st['network']
        m = QwenAdapter(data, net['gamma'], net['eps'].item())
    m.load_state_dict(st['network']); m.eval().requires_grad_(False)
    return m, rows, data, folder

# Split each model into encoder (to the site) and decoder (site to 72 logits).
def site_fns(which, m):
    if which == 'ward':
        def enc(x):              # x: (n,6,15) fields -> site (n,128) = token-0 representation
            return m.represent(x)[:, 0]
        def dec(h, x):
            return m.head(torch.cat([h, x[:, 0]], -1))
    else:
        def enc(inp):            # inp: (hidden, residual) -> site (n,5120) = standardised head input
            hidden, residual = inp
            h = residual + m.b(m.a(hidden))
            return (m.normalise(h) - m.centre) / m.scale
        def dec(h, inp):
            return m.head(h)
    return enc, dec

def joint(logits):
    return logits.softmax(-1).reshape(-1, 2, 6, 6)

def score(q7, shift):
    """q7: (7,2,6,6) predicted joints for the 7 BASE questions under `shift`. Returns max gap (pp) and per-question gaps."""
    ref = truth_scores(shift)
    bayes = risks(ref, actions(ref)); student = risks(ref, actions(np.asarray(q7, dtype=float)))
    gap = 100 * (student - bayes)
    return float(gap.max()), gap, float(100 * student.mean()), float(100 * bayes.mean())
