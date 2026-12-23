"""Linear decodability and matched interventions for time-supervised continuous WardPFNs."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parent
repo=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parents[1]
sys.path.insert(0,str(repo))
from causal_worlds import time_of_day_world as w, time_of_day_pfn as p, world3 as w3
torch.set_num_threads(2)
torch.manual_seed(175)
torch.set_grad_enabled(False)
p.RICH=False
w.set_world(3,history=(12,9,6,3,2,1,0))
K=25
def write(name,r):
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(r[0]))
        writer.writeheader()
        writer.writerows(r)
def data(seed,count):
    rng=np.random.default_rng(seed)
    raw=[w.sample(K*count,r,rng) for r in w3.WARDS3]
    x=np.concatenate([p.features(r) for r in raw])
    return torch.from_numpy(x.reshape(-1,K,x.shape[1])),np.concatenate([r['T'] for r in raw]),np.concatenate([r['clocks'][:,-1,0] for r in raw])
def phase(t):
    u=t*2*np.pi/24
    return np.column_stack([np.cos(u),np.sin(u)])
def time(z):return np.arctan2(z[:,1],z[:,0])*12/np.pi%24
def fit(x,y):
    u=x.numpy().astype(float)
    m=u.mean(0)
    u-=m
    bias=y.mean(0)
    W=np.linalg.solve(u.T@u+np.eye(u.shape[1]),u.T@(y-bias))
    return W,bias-m@W
def features(model,x):return torch.cat([model.represent(chunk).reshape(-1,128) for chunk in x.split(80)])
def output(model,h,x):
    logits=model.head(torch.cat([h,x.reshape(len(h),-1)],-1))
    prob=logits.softmax(-1).numpy()
    return time(prob@phase(w.GRID+1/24)),(prob@p.IN_WIN)>.5
A,train,_=data(55492,80)
B,test,clock=data(55592,40)
probe=[]
interchange=[]
model_ids=[]
def record(label,method,guess):
    err=abs(w.circ(guess-test)).reshape(len(w3.WARDS3),-1)
    for name,e in [('pooled',err.ravel())]+[(r.name,e) for r,e in zip(w3.WARDS3,err)]:
        probe.append(dict(model=label,method=method,condition=name,n=e.size,mae_minutes=60*e.mean(),
                          median_minutes=60*np.median(e),within_1h_pct=100*(e<=1).mean()))
record('baseline','first_clock',clock)
coef,bias=fit(A.flatten(0,1),phase(train))
record('baseline','raw_features',time(B.flatten(0,1).numpy()@coef+bias))
def matched():
    xtra={}
    for d in [3.,-3.]:
        S=w3.scenario_records(d,1000,35867)
        U=S['A'][0]
        lo,hi=U['T'],S['C'][0]['T']
        # Use independent noise for the additional same-fault comparison and share it within that comparison.
        base=w.sample(len(lo),w.TEST_REGIMES[0],np.random.default_rng(800+int(d)))
        rec={name:x for name,(x,_) in S.items()}
        rec.update(M=w3.rebuild(base,lo),N=w3.rebuild(base,hi))
        z={name:torch.from_numpy(p.features(x)).reshape(-1,K,p.n_features()) for name,x in rec.items()}
        assert torch.equal(z['A'][:,:,:9*w.R+1],z['B'][:,:,:9*w.R+1])
        assert torch.equal(z['A'][:,:,:8*w.R],z['C'][:,:,:8*w.R])
        assert torch.equal(z['A'][:,:,9*w.R+1:],z['C'][:,:,9*w.R+1:])
        assert np.max(abs(w.circ(hi-lo)-d))<1e-8
        for k,v in z.items():xtra.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in xtra.items()}
Z=matched()
def audit(name,model,trained):
    coef,bias=fit(features(model,A),phase(train))
    h=features(model,B)
    record(name,'hidden_linear',time(h.numpy()@coef+bias))
    if not trained:return
    record(name,'final_posterior',output(model,h,B)[0])
    U=torch.from_numpy(np.linalg.qr(coef)[0]).float()
    rng=np.random.default_rng(631)
    random=[torch.from_numpy(np.linalg.qr(rng.standard_normal((128,2)))[0]).float() for _ in range(12)]
    hidden={k:features(model,x) for k,x in Z.items()}
    for a,b in [('A','C'),('A','B'),('M','N')]:
        # Reverse every pair as well. Score agreement with the sign of its true shift.
        x=torch.cat([Z[a],Z[b]])
        h0=torch.cat([hidden[a],hidden[b]])
        h1=torch.cat([hidden[b],hidden[a]])
        donor=torch.cat([hidden['D'],hidden['B' if b=='C' else 'C']]) if a=='A' else None
        dt=np.repeat([3.,-3.,-3.,3.],1000)
        before,act0=output(model,h0,x)
        after,act1=output(model,h1,torch.cat([Z[b],Z[a]]))
        true0=np.arange(len(before))<2000
        eligible=(act0==true0)&(act1==~true0)
        def save(kind,est,act,rep=0):
            delta=w.circ(est-before)*np.sign(dt)
            err=abs(w.circ(est-after))
            interchange.append(dict(model=name,contrast=a+b,edit=kind,trial=rep,n=len(delta),
                    mean_hours_toward_donor=delta.mean(),median_hours_toward_donor=np.median(delta),
                    within_one_hour_of_donor_pct=100*(err<=1).mean(),eligible=int(eligible.sum()),
                    action_flips_eligible_pct=100*np.mean(act[eligible]!=act0[eligible])))
        save('original_both',after,act1)
        save('all_hidden',*output(model,h1,x))
        save('raw_only',*output(model,h0,torch.cat([Z[b],Z[a]])))
        if donor is not None:save('same_time_hidden',*output(model,donor,x))
        for j,M in enumerate([U]+random):
            new=h0+((h1-h0)@M)@M.T
            save('linear_plane' if j==0 else 'random_plane',*output(model,new,x),j)
if __name__=='__main__':
    audit('untrained',p.build_model().eval(),False)
    for path in sorted(repo.glob('checkpoints/any_source_can_shift/*/state.pt'),key=lambda x:('_seed' in str(x),str(x))):
        meta=json.loads(path.with_name('result.json').read_text())
        if meta['arm'] not in ('sources','breaks from 1 hour'):continue
        model=p.build_model()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        name=path.parent.name
        model_ids.append(dict(model=name,hash=hashlib.sha256(path.read_bytes()).hexdigest()))
        audit(name,model.eval(),True)
    assert len(model_ids)==6
    write('ward_decode.csv',probe)
    write('ward_edit.csv',interchange)
    write('ward_sources.csv',model_ids)
    for r in probe:
        if r['condition']=='pooled':print(r['model'],r['method'],round(r['mae_minutes'],2),round(r['within_1h_pct'],2))
    for con in ('AC','AB','MN'):
        for m in dict.fromkeys(q['edit'] for q in interchange):
            a=[r for r in interchange if r['contrast']==con and r['edit']==m]
            if a:print(con,m,*[round(np.mean([e[f] for e in a]),3) for f in ('mean_hours_toward_donor','within_one_hour_of_donor_pct','action_flips_eligible_pct')])
