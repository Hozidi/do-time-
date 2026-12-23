"""Frozen-model evaluation. The two stages are sequential and fail closed."""
from interface import *
from gate import eligible,actions,risks,truth_scores

def domains(stage):
    if stage=='pairs':return list(product((1,-1),repeat=2))
    if stage!='novel':raise ValueError(stage)
    new=(2,-2,3)
    return [(v,0) for v in new]+[(0,v) for v in new]+[
        p for p in product((1,-1)+new,repeat=2) if any(v in new for v in p)]
def lookup(counts):
    # A post-processing baseline has neither clamp data nor access to Qwen.
    # Regress unpaired counts in each single domain on ordinary event counts.
    ordinary,_,one=counts
    base=(ordinary/ordinary.sum(-1,keepdims=True)).reshape(7,2,6,6)
    target=(one/one.sum(-1,keepdims=True)).reshape(4,7,2,6,6)
    transforms={}
    for j,s in enumerate(SEEN):
        axis=2 if s[0] else 3
        inp=np.moveaxis(base,axis,-1).reshape(-1,6)
        out=np.moveaxis(target[j],axis,-1).reshape(-1,6)
        w=np.linalg.lstsq(inp,out,rcond=None)[0].clip(min=0)
        transforms[s]=w/w.sum(-1,keepdims=True)
    def evaluate(s):
        z=base.copy()
        for i,k in enumerate(s):
            if k:
                step=tuple(int(np.sign(k)) if j==i else 0 for j in range(2))
                mat=np.linalg.matrix_power(transforms[step],abs(k))
                z=np.moveaxis(np.moveaxis(z,i+2,-1)@mat,-1,i+2)
        return z
    return evaluate
def posterior(j):
    # Predicted event probabilities for mutually exclusive bins need not sum
    # exactly to one. Normalise only for this secondary diagnostic.
    a=j[:6,1]/j[:6].sum(1).clip(min=1e-15)
    return a/a.sum(0).clip(min=1.e-15)
def measure(agent,op,regression,s,infer):
    ref=truth_scores(s);ordinary=truth_scores((0,0))
    post=infer(agent,op,s)
    bayes=risks(ref,actions(ref));student=risks(ref,actions(post))
    prior=regression(s)
    def one(a):return risks(ref,actions(a))
    def add(name,value):controls[name]=float((value-bayes).max()*100)
    controls={}
    add('ignore',one(ordinary))
    reduce=tuple(i+2 for i,v in enumerate(s) if v)
    add('drop',one(np.broadcast_to(ordinary.sum(reduce,keepdims=True),ref.shape)))
    add('integer',one(np.roll(ordinary,s,axis=(2,3))))
    if all(s):
        # Use one fault, discarding the other. The true single-fault policy
        # receives the correct magnitude, even in the novel evaluation.
        simp=[one(truth_scores(q)) for q in ((s[0],0),(0,s[1]))]
        add('best_single',min(simp,key=lambda r:(r-bayes).max()))
    if max(map(abs,s))>1:
        near=tuple(int(np.sign(k)) for k in s)
        add('one_pulse',one(truth_scores(near)))
    add('regression',one(prior))
    tv=(abs(posterior(ref)-posterior(post)).sum(0)*.5*ref[6].sum(0)).sum()
    gap=100*(student-bayes)
    return dict(shift=list(s),agent_pct=(100*student).tolist(),bayes_pct=(100*bayes).tolist(),
        regressor_pct=(100*one(prior)).tolist(),max_gap_pp=gap.max(),mean_gap_pp=gap.mean(),
        posterior_tv=tv,control_max_gaps_pp=controls,passed=bool(gap.max()<3),
        all_controls_fail=bool(min(controls.values())>=3),
        naive_controls_fail=bool(min(v for k,v in controls.items() if k!='regression')>=3))
def summarise(rows):
    return dict(n=len(rows),passed=sum(r['passed'] for r in rows),
        mean_agent_pct=np.mean([r['agent_pct'] for r in rows]),
        mean_bayes_pct=np.mean([r['bayes_pct'] for r in rows]),
        mean_regression_pct=np.mean([r['regressor_pct'] for r in rows]),
        regression_passes=sum(r['control_max_gaps_pp']['regression']<3 for r in rows),
        mean_gap_pp=np.mean([r['mean_gap_pp'] for r in rows]),
        worst_gap_pp=max(r['max_gap_pp'] for r in rows),
        posterior_tv=np.mean([r['posterior_tv'] for r in rows]),
        naive_controls_fail=sum(r['naive_controls_fail'] for r in rows),
        all_controls_fail=sum(r['all_controls_fail'] for r in rows),
        agent_passes_where_all_controls_fail=sum(r['passed'] and r['all_controls_fail'] for r in rows))
def run(folder,stage,fitted,counts,infer):
    folder=Path(folder)
    g=eligible(folder)
    gh=digest(folder/'gate.json')
    if stage=='novel':
        pairs=read(folder/'pairs.json')
        if not (pairs['gate_hash']==gh and pairs['complete'] and pairs['weights_hash']==g['weights_hash']
         and pairs['stage']=='pairs' and [tuple(r['shift']) for r in pairs['rows']]==domains('pairs')
         and pairs['summary']==summarise(pairs['rows'])):raise RuntimeError('Combination evidence missing')
    agent,op,_=fitted
    if agent.training or any(p.requires_grad for p in agent.parameters()):raise ValueError('Trainable network')
    import torch
    # Verify the in-memory predictor matches the locked checkpoint.
    saved=torch.load(folder/'train.pt',map_location='cpu',weights_only=True)
    params=agent.state_dict()
    assert params.keys()==saved['network'].keys() and torch.equal(saved['transition'],op.cpu())
    assert all(torch.equal(saved['network'][k],v.cpu()) for k,v in params.items())
    regress=lookup(counts)
    result=dict(gate_hash=gh,weights_hash=g['weights_hash'],stage=stage,complete=False)
    path=folder/(stage+'.json')
    dump(path,result)
    rows=[measure(agent,op,regress,s,infer) for s in domains(stage)]
    result.update(complete=True,rows=rows,summary=summarise(rows))
    if stage=='novel':
        result.update(singles=summarise(rows[:6]),mixed=summarise(rows[6:]),pair_result_hash=digest(folder/'pairs.json'))
    dump(path,result)
    print(folder.name,stage,result['summary'],flush=True)
    return result
