"""Independent scalar-loop check and decision lower bounds computed after the main test."""
import csv,json
import numpy as np
from score import load,root,sequences,actual,risks,write
from device import devices,E,P
from learn import forecast
def verify():
    W,R=devices()
    trained=load()['Ward_120000_trained']
    def tv(a,b):return np.abs(a-b).sum(-1).max()/2
    np.testing.assert_allclose((W@R)[::2],(W@R)[1::2],atol=1e-14,rtol=0)
    cases=list(sequences())
    bounds=[]
    replay=[]
    for block,seqs in cases:
        for seq in seqs:
            truth=actual(seq)
            pred=forecast(trained,seq)
            loss,opt=risks(truth,pred)
            # Independently propagate six separate initial states and accumulate event risk.
            for i in range(48):
                def advance(w,r):
                    z=np.eye(6)
                    for d in seq:
                        for _ in range(d):z=np.einsum('ab,bc->ac',z,w)
                        z=np.einsum('ab,bc->ac',z,r)
                    return z
                F=advance(W[i],R[i])@E
                G=advance(trained['wait'][i],trained['read'][i])@trained['e']
                yes=np.zeros((7,36));no=yes.copy()
                yhat=yes.copy();nhat=yes.copy()
                for k in range(6):
                    phase=(k+sum(seq))%6
                    take=np.array([phase==j for j in range(6)]+[phase<3])
                    yes[take]+=P[k]*F[k]
                    no[~take]+=P[k]*F[k]
                    yhat[take]+=trained['p'][k]*G[k]
                    nhat[~take]+=trained['p'][k]*G[k]
                risk=np.where(yhat>nhat,no,yes).sum(1)
                base=np.minimum(yes,no).sum(1)
                np.testing.assert_allclose(risk,loss[i],atol=1e-12,rtol=0)
                np.testing.assert_allclose(base,opt[i],atol=1e-12,rtol=0)
            a,b=truth[::2],truth[1::2]
            mix=.5*(a+b)
            bound=risks(mix,mix)[1]-.5*(opt[::2]+opt[1::2])
            assert bound.min()>-1e-12
            for j,row in enumerate(bound):
                bounds.append(dict(block=block,schedule='-'.join(map(str,seq)),pair=j,
                      mean_unavoidable_pp=100*row.mean(),worst_question_pp=100*row.max(),
                      best_guarantee_impossible=int(row.max()>=.03),
                      learned_worst_question_pp=100*(loss-opt)[2*j:2*j+2].max()))
            replay.append(dict(block=block,schedule='-'.join(map(str,seq)),worst=100*(loss-opt).max(),
                               passes=int(((loss-opt).max(1)<.03).sum())))
    write('cadence_bounds.csv',bounds)
    write('replay.csv',replay)
    print('Verified',7*48*len(replay),'decisions by independent state propagation.')
    for block,_ in cases:
        sub=[r for r in bounds if r['block']==block]
        print(block,len(sub),'impossible',sum(r['best_guarantee_impossible'] for r in sub),
              'mean bound pp',np.mean([r['mean_unavoidable_pp'] for r in sub]),
              'max actual',max(r['learned_worst_question_pp'] for r in sub))
    # Test a policy restricted to the number of waits and reads, even knowing the device.
    A,B=actual((1,2)),actual((2,1))
    both=(A+B)/2
    floor=risks(both,both)[1]-(risks(A,A)[1]+risks(B,B)[1])/2
    print('order pair impossible',int((floor.max(1)>=.03).sum()),'of 48',
          'mean',floor.mean()*100,'worst',floor.max()*100)
    write('order_bounds.csv',[dict(device=i,mean_pp=100*x.mean(),worst_pp=100*x.max()) for i,x in enumerate(floor)])
    # Independent cross-check of the exact two-gap identification formula.
    errs=[]
    for w,r in zip(W,R):
        pi=np.linalg.pinv(E)
        def channel(d):
            obs=E.T@np.diag(P)@np.linalg.matrix_power(w,d)@r@E
            return np.diag(1/P)@pi.T@obs@pi
        a,b=channel(1),channel(2)
        u=b@np.linalg.inv(a)
        v=np.linalg.inv(u)@a
        errs.append(max(tv(w,u),tv(r,v)))
    assert max(errs)<1e-11
    print('exact identity max row TV',max(errs))
if __name__=='__main__':verify()
