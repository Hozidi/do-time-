"""Second readout and scalar reference. No primary simulator or decoder imports."""
import numpy as np
from itertools import product
def bisect(ask):
    rows={};qs=[]
    for node in 'TXY':
        block=np.empty((6,6,6))
        for i,j,k in product(range(6),repeat=3):
            if node=='T':
                prompt=(k,-1,i,j);v=None
            elif node=='X':
                prompt=(6,i,-1,j);v=k
            else:
                prompt=(6,i,j,-1);v=k
            # Build another hard alternative. Free X,Y entries are masked.
            initial=bool(ask(prompt,v,(4,k,k),1.))
            alt=(5 if initial else 1,k,k)
            l,r=0.,1.
            for _ in range(37):
                mid=(l+r)*.5
                if bool(ask(prompt,v,alt,mid))==initial:r=mid
                else:l=mid
            q=.5*(l+r)
            qs.append(q)
            # For positive event the switch solves q*p=q*(1-p)+1-q.
            if node=='T':block[i,j,k]=.5/q if initial else 1-.5/q
            else:block[i,j,k]=(1-q)/q
        rows[node]=block
    return rows,np.asarray(qs)
def exact_rows(version='main'):
    # Implement conditionals from the study specification independently.
    prior=[12,18,16,24,11,19]
    if version=='prior':prior[0],prior[3]=prior[3],prior[0]
    order=[[2,5,1,3,0,4],[4,0,3,2,5,1]]
    quality=[[83,67,80,64,79,71],[74,82,59,81,66,84]]
    def read(node,i,a):
        r=quality[node][i]
        delta=(order[node].index(a)-i)%6
        if delta==0:return r/100
        if delta==1:return (91-r)*58/10000
        if delta==5:return (91-r)*42/10000
        return .03
    m={n:np.zeros((6,6,6)) for n in 'TXY'}
    for i,j,k in product(range(6),repeat=3):
        m['T'][i,j,k]=prior[k]/100
        m['X'][i,j,k]=read(0,i,k)
        m['Y'][i,j,k]=read(1,j if version=='rewired' else i,k)
    return m
def enumerate_law(shift=(0,0)):
    m=exact_rows()
    out=np.zeros((7,2,6,6))
    for t,x,y in product(range(6),repeat=3):
        p=m['T'][0,0,t]*m['X'][t,y,x]*m['Y'][t,x,y]
        for e in range(7):
            out[e,int(t==e if e<6 else t<3),x,y]+=p
    for node,d in enumerate(shift):
        order=([2,5,1,3,0,4],[4,0,3,2,5,1])[node]
        for _ in range(abs(d)):
            old=np.moveaxis(out,node+2,0)
            new=np.zeros_like(old)
            for pos,c in enumerate(order):
                a=[4,8,13,5,11,7][(pos+2*node)%6]/100
                newer=order[(pos+(1 if d>0 else -1))%6]
                other=order[(pos-(1 if d>0 else -1))%6]
                new[c]+=old[c]*a;new[newer]+=old[c]*(.975-a);new[other]+=old[c]*.025
            out=np.moveaxis(new,0,node+2)
    return out
