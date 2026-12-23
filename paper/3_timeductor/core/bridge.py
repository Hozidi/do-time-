"""Post-hoc behavioural identification of local changes. The decoder uses only actions."""
from interface import *
def decision_callback(trained):
    def ask(s,e,x,y,hard,q):
        # For the hard branch, time is clamped to a point in a known bin
        # and both readings are fixed to the observed values x,y.
        if tuple(hard[1:])!=(x,y):raise ValueError('Evidence mismatch')
        j=trained(s)[e,:,x,y]
        favours=1 if hard[0]==e else -1
        return q*(j[1]-j[0])+(1-q)*favours>0
    return ask
def extract_joint(ask,s):
    m=np.zeros((6,6,6))
    for e,x,y in product(STATES,repeat=3):
        pos=ask(s,e,x,y,(e,x,y),1.)
        hard=((e+1)%6 if pos else e,x,y)
        lo,hi=0.,1.
        if ask(s,e,x,y,hard,0.)==pos:raise RuntimeError('Invalid anchor')
        for _ in range(42):
            q=(hi+lo)/2
            if ask(s,e,x,y,hard,q)==pos:hi=q
            else:lo=q
        m[e,x,y]=(1 if pos else -1)*(1/(.5*(lo+hi))-1)
    # Each cell has one common evidence mass. Independent neural predictions
    # need not obey that identity, so measure violations before projection.
    evidence=m.sum(0)/(2-6)
    raw=(m+evidence[None])/2
    z=raw.clip(min=0)
    return z/z.sum(),dict(negative_mass=-np.minimum(raw,0).sum(),unnormalised_sum=raw.sum(),
                         min_raw=raw.min())
def projected(base,one,axis):
    a=np.moveaxis(base,axis,-1).reshape(-1,6)
    b=np.moveaxis(one,axis,-1).reshape(-1,6)
    raw=np.linalg.lstsq(a,b,rcond=None)[0]
    z=raw.clip(min=0)
    if z.sum(1).min()<=0:raise ValueError('Unidentifiable operator')
    return z/z.sum(1,keepdims=True),np.linalg.cond(a)
def rollout(z,maps,s):
    w=z.copy()
    for i,k in enumerate(s):
        if k:
            step=tuple(int(np.sign(k)) if j==i else 0 for j in range(2))
            a=np.moveaxis(w,i+1,-1)
            for _ in range(abs(k)):a=a@maps[step]
            w=np.moveaxis(a,-1,i+1)
    return w
def joint_scores(z):
    yes=np.concatenate((z,z[:3].sum(0,keepdims=True)))
    return np.stack((z.sum(0)[None]-yes,yes),axis=1)
