"""Decision-only Richens and Everitt readout. No agent, simulator or truth imports."""
from interface import *
N=262144
def edges(tables):
    result=[]
    for node,arr in tables.items():
        for axis,other in enumerate(k for k in 'TXY' if k!=node):
            z=np.swapaxes(arr,axis,0)
            if max(np.abs(z-u).sum(-1).max()/2 for u in z)>.12:result.append(other+'->'+node)
    return sorted(result)
def design():
    for spec in TIME:
        e,t,x,y=spec
        yield 'T',(x,y,e),spec,None
    for spec in XFREE:
        e,t,x,y=spec
        for a in STATES:yield 'X',(t,y,a),spec,a
    for spec in YFREE:
        e,t,x,y=spec
        for a in STATES:yield 'Y',(t,x,a),spec,a
def anchor(spec,symbol,yes):
    _,t,x,y=spec
    return (0 if yes else 3,symbol if x==-1 else 0,symbol if y==-1 else 0)
def recover(ask):
    u=np.sort(np.random.default_rng(716321).uniform(size=N))
    tables={n:np.full((K,K,K),np.nan) for n in 'TXY'}
    critical=[]
    for n,idx,spec,symbol in design():
        first=bool(ask(spec,symbol,anchor(spec,symbol,True),1.))
        hard=anchor(spec,symbol,not first)
        if bool(ask(spec,symbol,hard,0.))==first or bool(ask(spec,symbol,hard,1.))!=first:
            raise ValueError('Invalid endpoint behaviour')
        replies=ask(spec,symbol,hard,u)
        if replies.shape!=u.shape or replies.dtype!=np.bool_:raise ValueError('Only binary actions accepted')
        selected=replies!=first
        if (selected[1:]&~selected[:-1]).any():raise ValueError('Multiple switches')
        # Algorithm 1. Count uniform mixture probabilities selecting the hard action.
        q=np.count_nonzero(selected)/N
        if q<=0 or q>=1:raise ValueError('No measurable crossing')
        critical.append(q)
        m=1/q-1
        if n=='T':p=(1+(1 if first else -1)*m)/2
        else:p=m
        tables[n][idx]=p
    return tables,edges(tables),np.array(critical)
