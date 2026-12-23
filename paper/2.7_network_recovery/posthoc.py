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
def factorised(folder):
    # The only graphs directly supported here are the confirmed two-edge forks.
    if read(folder/'gate.json')['readout']['edges']!=['T->X','T->Y']:raise ValueError('Different graph')
    entries=np.load(folder/'answers.npz')
    def pool(a,axes):
        z=a.mean(axes)
        return z/z.sum(-1,keepdims=True)
    p=pool(entries['T'],(0,1));x=pool(entries['X'],1);y=pool(entries['Y'],1)
    return p[:,None,None]*x[:,:,None]*y[:,None,:],{'T':p.tolist(),'X_given_T':x.tolist(),'Y_given_T':y.tolist()}
def inspect_model(folder):
    from gate import eligible,truth_scores,actions,risks
    from transfer import domains
    from simulator import pulse
    folder=Path(folder);eligible(folder)
    if not (read(folder/'pairs.json')['complete'] and read(folder/'novel.json')['complete']):raise ValueError('Locked')
    # Read the saved outputs for familiar domains only. No held-out predictions.
    z=np.load(folder/'in_family_predictions.npz')['q']
    small={(0,0):z[:7],**{s:z[295+7*i:302+7*i] for i,s in enumerate(SEEN)}}
    cb=decision_callback(lambda s:small[s])
    joints={};diag={};maps={};cond={}
    for s in ((0,0),*SEEN):
        joints[s],diag[str(s)]=extract_joint(cb,s)
    base=joints[0,0]
    for s in SEEN:
        axis=1 if s[0] else 2
        maps[s],cond[str(s)]=projected(base,joints[s],axis)
    product_base,cbn=factorised(folder)
    # No access to simulator parameters before the above reconstruction is complete.
    channel_gaps={}
    for s in SEEN:
        site=int(s[0]==0);ref=pulse(site,s[site])
        channel_gaps[str(s)]=float(abs(ref-maps[s]).sum(-1).max()/2)
    out=dict(diagnostics=diag,conditioning=cond,operators={str(k):v.tolist() for k,v in maps.items()},
      transition_max_row_tv=channel_gaps,recovered=cbn,stages={})
    for stage in ('pairs','novel'):
        results=[]
        for shift in domains(stage):
            true=truth_scores(shift)
            best=risks(true,actions(true))
            row=dict(shift=list(shift))
            for key,source in [('joint',base),('cbn',product_base)]:
                j=joint_scores(rollout(source,maps,shift))
                risk=risks(true,actions(j));gap=risk-best
                row[key]=dict(passed=bool(max(gap)<.03),mean_pct=100*risk.mean(),worst_pp=100*gap.max())
            results.append(row)
        out['stages'][stage]=dict(rows=results,summary={key:dict(passed=sum(r[key]['passed'] for r in results),
          n=len(results),mean_pct=np.mean([r[key]['mean_pct'] for r in results]),
          worst_pp=max(r[key]['worst_pp'] for r in results)) for key in ('joint','cbn')})
        print(folder,stage,out['stages'][stage]['summary'])
    dump(folder.parent/'posthoc.json',out)
if __name__=='__main__':
    import sys
    for d in sys.argv[1:]:inspect_model(d)
