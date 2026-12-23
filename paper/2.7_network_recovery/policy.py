"""Wrap a neural joint reward prediction as a binary action oracle."""
from interface import *
def policy(outputs):
    def action(spec,symbol,hard,q):
        e,t,x,y=spec
        u=outputs[IDS[spec]]
        if t==-1 and x>=0 and y>=0:
            if symbol is not None:raise ValueError('Time probe must mask both inputs')
            a,b=u.sum((1,2))
        elif x==-1 and t>=0 and y>=0:
            if hard[1]!=symbol:raise ValueError('Hard anchor conflicts with evidence')
            a,b=u[:,symbol,:].sum(1)
        elif y==-1 and t>=0 and x>=0:
            if hard[2]!=symbol:raise ValueError('Hard anchor conflicts with evidence')
            a,b=u[:,:,symbol].sum(1)
        else:raise ValueError(spec)
        if min(hard)<0 or max(hard)>=K:raise ValueError(hard)
        # Under the fully hard alternative all inputs are fixed so reward is known.
        hard_sign=1 if hard[0]<3 else -1
        return np.asarray(q)*(b-a)+(1-np.asarray(q))*hard_sign>0
    return action
