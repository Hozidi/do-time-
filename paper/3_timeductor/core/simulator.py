"""Simulator, true laws and training draws. Never imported by the neural models or decoder."""
from interface import *
P=np.array([.12,.18,.16,.24,.11,.19])
KEYS=np.array([[2,5,1,3,0,4],[4,0,3,2,5,1]])
def kernels(variant='main'):
    p=P.copy()
    if variant=='prior':p[[0,3]]=p[[3,0]]
    tables=[]
    for key,reliability in zip(KEYS,[[.83,.67,.80,.64,.79,.71],[.74,.82,.59,.81,.66,.84]]):
        a=np.zeros((K,K))
        for i,r in enumerate(reliability):
            a[i,key]=np.roll([r,(.91-r)*.58,.03,.03,.03,(.91-r)*.42],i)
        tables.append(a)
    return p,*tables
def pulse(site,sign):
    key=KEYS[site]
    u=np.zeros((K,K))
    for phase,code in enumerate(key):
        stick=(.04,.08,.13,.05,.11,.07)[(phase+2*site)%K]
        u[code,code]=stick
        u[code,key[(phase+sign)%K]]=1-stick-.025
        u[code,key[(phase-sign)%K]]=.025
    return u
def law(spec,variant='main',shift=(0,0)):
    e,t,x,y=spec
    p,a,b=kernels(variant)
    if t>=0:p=np.eye(K)[t]
    if x>=0:a=np.broadcast_to(np.eye(K)[x],(K,K))
    if y>=0:b=np.broadcast_to(np.eye(K)[y],(K,K))
    for k,s in enumerate(shift):
        if s:
            mat=np.linalg.matrix_power(pulse(k,int(np.sign(s))),abs(s))
            if k==0:a=a@mat
            else:b=b@mat
    # T has constant density P[i]/4 on interval i. Integration is exact.
    z=p[:,None,None]*a[:,:,None]*(b[None,:,:] if variant=='rewired' else b[:,None,:])
    yes=event(np.arange(K),e)
    out=np.stack([z[~yes].sum(0),z[yes].sum(0)])
    assert abs(out.sum()-1)<1e-12
    return out
def examples(seed):
    rng=np.random.default_rng(seed)
    def draws(l,n):
        return rng.multinomial(n,l.ravel())
    natural=[law(p) for p in BASE]
    base=np.stack([draws(l,120000) for l in natural])
    trials=[]
    for spec in PLANS[len(BASE):]:
        u=law(spec)
        trials.append([draws(r*u+(1-r)*natural[spec[0]],24000) for r in RATES])
    shifts=np.stack([[draws(law(spec,shift=s),60000) for spec in BASE] for s in SEEN])
    return base,np.array(trials),shifts
