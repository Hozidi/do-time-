"""Public decision and intervention alphabet. No simulator imports."""
from pathlib import Path
import hashlib,json,os
from itertools import product
import numpy as np
K=6
STATES=range(K)
EVENTS=range(K+1)
AM=6
# Each tuple encodes a time question, time clamp, X clamp and Y clamp.
# -1 indicates no clamp. With both displays fixed, event e implements the
# two-state coarsening of time into one morning and one afternoon value.
BASE=[(e,-1,-1,-1) for e in EVENTS]
TIME=[(e,-1,x,y) for x,y,e in product(STATES,repeat=3)]
XFREE=[(AM,t,-1,y) for t,y in product(STATES,repeat=2)]
YFREE=[(AM,t,x,-1) for t,x in product(STATES,repeat=2)]
PLANS=BASE+TIME+XFREE+YFREE
IDS={p:i for i,p in enumerate(PLANS)}
SEEN=((1,0),(-1,0),(0,1),(0,-1))
RATES=(.55,.80)
PIN='cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8'
MODEL='Qwen/Qwen2.5-14B-Instruct'
ROOT=Path(__file__).resolve().parent
def event(t,e):return t<3 if e==AM else t==e
def support():
    lab,xs,ys=np.indices((2,K,K))
    result=[]
    for e,t,x,y in PLANS:
        ok=np.ones((2,K,K),dtype=bool)
        if x>=0:ok&=xs==x
        if y>=0:ok&=ys==y
        if t>=0:ok&=lab==event(t,e)
        result.append(ok.ravel())
    return np.array(result)
def prompt(p):
    e,t,x,y=p
    value=lambda n:'*' if n<0 else str(n)
    return f'T{value(t)} X{value(x)} Y{value(y)} ?{e}'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plan():
    h=digest(ROOT/'PLAN.md')
    if h!=(ROOT/'PLAN.sha256').read_text().split()[0]:raise RuntimeError('Study plan changed')
    return h
def dump(path,r):
    p=Path(path)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(r,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
    os.replace(tmp,p)
def read(path):return json.loads(Path(path).read_text())
