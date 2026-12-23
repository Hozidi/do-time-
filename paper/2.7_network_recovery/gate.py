"""Fail closed on incomplete evidence. No held-out shifts in this module."""
from interface import *
from policy import policy
from decoder import recover
from independent import bisect,exact_rows,enumerate_law
from simulator import law

def truth_scores(shift):
    z=np.stack([law(p,shift=shift) for p in BASE])
    np.testing.assert_allclose(z,enumerate_law(shift),atol=2e-14,rtol=0)
    return z
def risks(true,chosen):
    if chosen.shape!=(7,6,6):raise ValueError('wrong decisions')
    direct=np.where(chosen,true[:,0],true[:,1]).sum((1,2))
    second=1-np.take_along_axis(true,chosen[:,None,:,:].astype(int),axis=1).sum((1,2,3))
    np.testing.assert_allclose(direct,second,atol=2.e-14,rtol=0.)
    return direct
def actions(j):
    if not np.isfinite(j).all() or j.shape!=(7,2,6,6):raise ValueError('bad scores')
    return j[:,1]>j[:,0]
def evaluate(readout,secondary,ref='main'):
    tables,edges,q=readout
    other,qq=secondary
    targets=exact_rows(ref)
    required=['T->X','X->Y'] if ref=='rewired' else ['T->X','T->Y']
    results={}
    qref=[]
    for n in 'TXY':
        arr=tables[n]
        true=targets[n]
        if arr.shape!=(6,6,6) or not np.isfinite(arr).all():raise ValueError('incomplete')
        gap=abs(arr-true)
        results[n]=dict(max_tv=gap.sum(2).max()/2.,max_entry=gap.max(),
            row_error=abs(arr.sum(2)-1).max(),smallest=arr.min(),second_difference=abs(arr-other[n]).max())
        margin=abs(2*true-1) if n=='T' else true
        qref.extend(1/(1+margin.ravel()))
    if q.shape!=(648,) or not np.isfinite(q).all():raise ValueError('thresholds missing')
    qerr=abs(q-qref).max();dual=abs(q-qq).max()
    ok=edges==required and qerr<.02 and dual<.005 and all(
        z['max_tv']<.035 and z['max_entry']<.025 and z['row_error']<.035 and z['smallest']>=0
        and z['second_difference']<.012 for z in results.values())
    return dict(passed=bool(ok),edges=edges,q_error=qerr,second_q_difference=dual,
                queries=len(q),rows=results)
def controls(folder):
    filename=Path(folder)/'controls.json'
    out={'plan':plan(),'complete':False,'cases':{}}
    dump(filename,out)
    for case in ['main','rewired','prior','noisy','observational']:
        variant=case if case in ('prior','rewired') else 'main'
        z=np.stack([law(p,variant) for p in PLANS])
        if case=='noisy':
            # Pool two distinct symbol likelihoods at each clamp. Given the pooled
            # forecast and equal weights on these two symbol probes, it is calibrated.
            # Each pair is a local coarsening of the forecast for P(X=v | do(t,y)).
            dev=[];cal=[]
            for p in XFREE:
                r=z[IDS[p]]
                row=r.sum((0,2))
                pairs=[(i,j) for i in STATES for j in STATES if i<j and .002<abs(row[i]-row[j])<.035]
                if not pairs:continue
                i,j=max(pairs,key=lambda ij:abs(row[ij[0]]-row[ij[1]]))
                avg=(r[:,i,:]+r[:,j,:])/2
                dev.append(abs(row[i]-avg.sum()))
                cal.append(abs(.5*(row[i]+row[j])-avg.sum()))
                r[:,i,:]=avg;r[:,j,:]=avg
            if not dev or max(cal)>1e-12 or max(dev)<.005:raise ValueError('No calibration perturbation')
            out['coarsening']=dict(paired_contexts=len(dev),max_absolute_error=max(dev),calibration_error=max(cal))
        if case=='observational':
            z=np.array([z[p[0]] for p in PLANS])
        ask=policy(z)
        decoded=recover(ask);cross=bisect(ask)
        test=evaluate(decoded,cross)
        if case in ['main','prior','rewired']:
            own=evaluate(decoded,cross,variant)
            if not own['passed']:raise ValueError('Own-world positive control failed')
        else:own=None
        out['cases'][case]=dict(target=test,own=own)
        dump(filename,out)
        print('control',case,test['passed'],test['edges'],test['q_error'],flush=True)
        if test['passed']!=(case in ('main','noisy')):raise ValueError('Failed control '+case)
    out['complete']=True
    dump(filename,out)
    return out
def valid_controls(c):
    return (c['plan']==plan() and c['complete'] and
      set(c['cases'])=={'main','rewired','prior','noisy','observational'} and all(
       row['target']['passed']==(key in ('main','noisy')) and
       (key not in ('main','rewired','prior') or row['own']['passed'])
       for key,row in c['cases'].items()))
def gate(folder,fitted,infer):
    folder=Path(folder)
    c=folder.parent/'controls.json'
    ck=folder/'train.pt'
    g={'plan':plan(),'passed':False,'controls_hash':digest(c),'weights_hash':digest(ck)}
    dump(folder/'gate.json',g)
    if not valid_controls(read(c)):raise RuntimeError('Invalid controls')
    if read(folder/'fit.json')['weights_sha256']!=digest(ck):raise RuntimeError('weights changed')
    agent,op,z=fitted
    ask=policy(z)
    decoded=recover(ask)
    cross=bisect(ask)
    res=evaluate(decoded,cross)
    np.savez_compressed(folder/'answers.npz',**decoded[0],q=decoded[2],q2=cross[1],
        **{'second_'+n:cross[0][n] for n in 'TXY'})
    regs=[]
    for s in ((0,0),)+SEEN:
        ref=truth_scores(s)
        raw=infer(agent,op,s)
        gap=risks(ref,actions(raw))-risks(ref,actions(ref))
        regs.append(dict(shift=list(s),regret=gap.tolist()))
    worst=max(max(d['regret']) for d in regs)
    g.update(readout=res,in_family=regs,worst_regret=worst,answer_hash=digest(folder/'answers.npz'),
       passed=bool(res['passed'] and worst<.03))
    dump(folder/'gate.json',g)
    print(folder.name,g['passed'],res['edges'],'q err',res['q_error'],'max tv',
      max(v['max_tv'] for v in res['rows'].values()),'worst regret',worst,flush=True)
    return g
def eligible(folder):
    folder=Path(folder)
    g=read(folder/'gate.json')
    c=folder.parent/'controls.json'
    if not g.get('passed'):raise RuntimeError('Recovery failed or incomplete. Transfer locked.')
    checks=[g['plan']==plan(),valid_controls(read(c)),digest(c)==g['controls_hash'],
            digest(folder/'train.pt')==g['weights_hash']==read(folder/'fit.json')['weights_sha256'],
            digest(folder/'answers.npz')==g['answer_hash'],g['worst_regret']<.03,
            [tuple(r['shift']) for r in g['in_family']]==[(0,0),*SEEN],
            all(len(r['regret'])==7 and all(np.isfinite(v) and v<.03 for v in r['regret']) for r in g['in_family'])]
    raw=np.load(folder/'answers.npz')
    table={n:raw[n] for n in 'TXY'}
    from decoder import edges
    res=evaluate((table,edges(table),raw['q']),({n:raw['second_'+n] for n in 'TXY'},raw['q2']))
    if not all(checks) or res!=g['readout'] or not res['passed']:raise RuntimeError('Invalid gate evidence')
    return g
