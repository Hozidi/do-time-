"""The device simulator. Learners never receive the hidden matrices."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
from simulator import kernels
P,X,Y=kernels()
E=(X[:,:,None]*Y[:,None,:]).reshape(6,36)
def devices():
    rng=np.random.default_rng(427301)
    # Free-running with a fallible read update, or almost stationary between reads.
    turn=np.roll(np.eye(6),1,axis=1)
    out=[]
    for pair in range(24):
        swap=np.eye(6)
        i=rng.integers(0,6)
        j=(i+1)%6
        swap[[i,j]]=swap[[j,i]]
        if pair%2:
            a,b=(i+3)%6,(i+4)%6
            swap[[a,b]]=swap[[b,a]]
        def perturb(z):
            epsilon=rng.uniform(.025,.115,(6,1))
            return (1-epsilon)*z+epsilon*rng.dirichlet([1.]*6,size=6)
        w=perturb(turn)
        r=perturb(swap)
        altw=w@turn.T
        altr=turn@r
        assert np.allclose(w@r,altw@altr)
        assert not np.allclose(w@w@r,altw@altw@altr)
        out.extend([(w,r),(altw,altr)])
    return np.array(out).transpose(1,0,2,3)
def calibrate(N):
    rng=np.random.default_rng([30307,N])
    w,r=devices()
    out=[]
    for d in [1,2]:
        pair=E.T @ (P[:,None]*np.linalg.matrix_power(w,d)@r) @ E
        J=np.array([rng.multinomial(N,z.ravel()).reshape(36,36) for z in pair])/N
        if d==1:J[1::2]=J[::2]
        out.append(J)
    return out
