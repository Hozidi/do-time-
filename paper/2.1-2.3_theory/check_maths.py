"""Independent deterministic numerical checks for the equations in Draft 8.
No training, patient data, saved model access, or network calls. Run with numpy and scipy.
"""
from itertools import product
import math
from math import sqrt, log
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

def delta(n,r):
    # Posterior derived directly in increment coordinates (tau = 1).
    L=np.tril(np.ones((n,n)))
    B=np.linalg.inv(np.eye(n)+L.T@L/r**2)
    A=L@B@L.T
    return .5*np.log(np.diag(A)/np.diag(B)).sum()

def other(n,r):
    D=np.eye(n)-np.eye(n,k=-1)
    s=r*r
    P=np.linalg.inv(np.eye(n)+s*D.T@D)
    a=np.diag(P)
    d=np.sqrt(1+4*s)
    rho=(d-1)/(d+1)
    j=np.arange(1,n+1)
    assert np.all(np.abs(a-1/d)<=s/d*(rho**j+(1-rho)*rho**(n-j))+2e-12)
    assert np.min((np.diag(P@P)-a*a)/(s*a*(1-a)))>0
    x=.5*np.log(s*a/(1-a)).sum()
    if n==2:
        assert abs(x-.5*log((1+2*s)/(2+s)))<2e-11
    return x
maxerr=0
for n in (2,3,4,8,16,32,64,128):
    for r in (.05,.4,1,1.2,np.sqrt(2),2.,5.,20.):
        maxerr=max(maxerr,abs(delta(n,r)-other(n,r)))
    print('chain',n, 'threshold',round(brentq(lambda r:delta(n,r),.5,2),8))
print('max discrepancy',maxerr)
assert maxerr<1e-9
light=lambda t:max(0, math.cos(math.pi*((t%24)-12)/12))
print('light 8 and 11',light(8),light(11))
for t,a in [(21,3),(0,0)]:
    print('clocks', [(t+a-h)%24 for h in (12,9,0)],'light',[round(light(t-h),9) for h in (12,9,0)])
print('ordered correct %',ndtr((1-1/sqrt(2))/(.07*sqrt(2)))*100)
# Discrete exhaustive overlap of two arbitrary-fault balls, checking Prop. 2.
count=0
for k in range(1,5):
    code=np.array(list(product(range(3),repeat=k)))
    dist=(code[:,None]!=code[None]).sum(-1)
    for f in range(k+1):
        adj=(dist<=f).astype(int)
        assert np.array_equal(adj@adj.T==0,dist>=2*f+1)
        count+=len(code)**2
print('ordered word-pair / fault-budget checks',count)
# The two-intervention lower bound, and Prop. 1, by exhaustive search over all policies.
rng=np.random.default_rng(529)
for _ in range(100):
    p=rng.dirichlet(np.ones(5),size=2)
    Q=rng.integers(0,4,size=(2,5,2))
    gap=Q.max(2,keepdims=True)-Q
    regrets=np.array([(p*gap[:,np.arange(5),a]).sum(1) for a in product([0,1],repeat=5)])
    best=regrets.mean(1).min()
    conflict=(np.diff(Q,axis=2).squeeze().prod(0)<0)
    expr=.5*np.min(p*gap.max(2),axis=0)[conflict].sum()
    assert abs(expr-best)<1e-12 and expr<=regrets.max(1).min()+1e-12
    assert bool((regrets.max(1)==0).any())==bool(not conflict.any())
print('100 finite decision models checked')
g=np.arange(288)/12
k=np.array([8,17,21])
def inside(t,w):
    return (abs(t[:,None]-k)<=w).any(1)
for label,t in [('left',g),('centre',g+1/24)]:
    p=1/48+inside(t,1.5)/18
    print(label,inside(t,.75).sum(),(p/p.sum())[inside(t,.75)].sum())
# Equiprobable zero-offset vs three-hour-fast clock with no measurement noise.
p8=1/48+1/18
p11=1/48
print('illustration only: T=8 vs T=11 relative prior at equal offset weights',p8/p11)
# Code for section 2.7 independent of the simulator, in positive random models.
maxgap=0
for _ in range(1000):
    prior=rng.dirichlet(np.ones(6))
    L,M=rng.uniform(.001,.999,size=(2,2,6))
    def post(a,b):
        z=prior*L[a]*M[b]
        return z/z.sum()
    pred=post(1,0)*post(0,1)/post(0,0)
    maxgap=max(maxgap,np.max(abs(pred/pred.sum()-post(1,1))))
print('posterior composition max residual',maxgap)
assert maxgap<1e-12
# Appendix D exact threshold from binary decision with unnormalised endpoint margins.
for _ in range(1000):
    z0,z1=rng.uniform(.01,3,2)
    m0=rng.uniform(0,.499)
    m1=rng.uniform(.501,1)
    qt=z0*(.5-m0)/(z0*(.5-m0)+z1*(m1-.5))
    qb=brentq(lambda q:(1-q)*z0*(m0-.5)+q*z1*(m1-.5),0,1)
    assert abs(qt-qb)<1e-11
print('1000 interior switches checked')
