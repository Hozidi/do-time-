"""Inference from unlabeled endpoint frequencies J1 and J2 and a nominal channel."""
import numpy as np
def simplex(z):
    u=np.sort(z,axis=-1)[...,::-1]
    b=(u.cumsum(-1)-1)/np.arange(1,z.shape[-1]+1)
    return np.maximum(0,z-b.max(-1,keepdims=True))
def estimate(E,obs):
    d=np.linalg.pinv(E)
    l=[]
    for J in obs:
        m=d.T@J@d
        assert np.all(m.sum(2)>0)
        l.append(simplex(m/m.sum(2,keepdims=True)))
    return l
def identify(k1,k2):
    w=simplex(k2@np.linalg.inv(k1))
    r=simplex(np.linalg.solve(w,k1))
    return w,r
def train(k1,k2):
    """Each action has six rows of six logits. Learn on the two familiar gaps only."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(341)
    a,b=(torch.tensor(x,dtype=torch.float64) for x in (k1,k2))
    logits=torch.nn.Parameter(torch.zeros(2,*a.shape,dtype=torch.float64))
    opt=torch.optim.Adam([logits],lr=.16)
    for step in range(700):
        w,r=logits.softmax(-1)
        # Auxiliary consistency on W K1 = K2 avoids arbitrary factorizations of K1.
        pred=w@r
        def ce(x,y):return -(x*y.clamp_min(1e-14).log()).sum()
        loss=ce(b,w@a)+ce(a,pred)+ce(b,w@pred)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tuple(logits.detach().softmax(-1).numpy())
def factors(E,obs):
    k1,k2=estimate(E,obs)
    w,r=identify(k1,k2)
    return dict(wait=w,read=r,one=k1,two=k2)
def transition(model,seq,mode):
    k1,k2=model['one'],model['two']
    if mode=='time':return np.linalg.matrix_power(k1,sum(seq))
    if mode=='reads':return np.linalg.matrix_power(k1,len(seq))
    z=np.eye(6)
    for lag in seq:
        if mode=='lookup':
            next_step=k2 if lag==2 else np.linalg.matrix_power(k1,lag)
        else:
            next_step=np.linalg.matrix_power(model['wait'],lag)@model['read']
        z=z@next_step
    return z
def forecast(model,seq,mode='recurrent'):
    k=transition(model,seq,mode)
    return np.roll(model['p'][:,None]*(k@model['e']),sum(seq),axis=1)
