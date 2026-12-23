"""Post-hoc conflict control. Every donor time conflicts with the recipient server."""
from followup import patterns
from ward import *
rng=np.random.default_rng(838204)
D=np.array([2,-2,3,-3,4,-4,5,-5,6,-6])
N=500
d=D.repeat(N)
n=len(d)
t=rng.uniform(0,24,n)
def sim(T,base,srv=0.):
    x=w3.rebuild(base,T,srv=srv)
    return torch.from_numpy(p.features(x)).reshape(-1,K,p.n_features())
r=w.sample(n,w.TEST_REGIMES[0],rng)
s=w.sample(n,w.TEST_REGIMES[0],rng)
x=sim(t,r,d[:,None,None])
y=sim(t-d,s)
ys=sim(t,s)
truth=t-d
cross=w.in_window(t)!=w.in_window(truth)
rows=[]
for path in sorted(repo.glob('checkpoints/any_source_can_shift/*/state.pt'),key=lambda x:('_seed' in str(x),str(x))):
    meta=json.loads(path.with_name('result.json').read_text())
    if meta['arm'] not in ('sources','breaks from 1 hour'):continue
    model=p.build_model()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    model.eval()
    dirs=patterns(features(model,A))
    h,k,l=[features(model,v) for v in [x,y,ys]]
    initial,initial_act=output(model,h,x)
    def assess(method,result,seed=0):
        a,u=result
        err=np.abs(w.circ(a-truth))
        move=w.circ(a-initial)*np.sign(d)
        m=np.abs(move)
        for shift in [0,*D]:
            ix=(d==shift) if shift else np.ones(len(d),bool)
            ix1=ix&cross
            ix0=ix&~cross
            rows.append(dict(model=path.parent.name,shift=shift,method=method,trial=seed,n=int(ix.sum()),
                     n_action_change=int(ix1.sum()),mean_abs_move=m[ix].mean(),median_abs_move=np.median(m[ix]),
                     within_hour=100*(err[ix]<=1).mean(),within_hour_no_action_change=100*(err[ix0]<=1).mean(),
                     mean_abs_target_error=err[ix].mean(),true_target_action_pct=100*(u[ix1]==w.in_window(truth)[ix1]).mean(),
                     true_base_action_pct=100*(u[ix]==w.in_window(t)[ix]).mean(),
                     within_hour_of_clock=100*(np.abs(w.circ(a-(t+d)))[ix]<=1).mean(),within_hour_of_base=100*(np.abs(w.circ(a-t))[ix]<=1).mean()))
    assess('unedited',(initial,initial_act))
    assess('normal_donor',output(model,k,y))
    assess('full_hidden',output(model,k,x))
    def edit(source,U):return ((source-h)@U)@U.T
    for key in ['time_6','fault_6','random_6']:
        assess(key,output(model,h+edit(k,dirs[key]),x))
    assess('same_time_control',output(model,h+edit(l,dirs['time_6']),x))
    delta=edit(k,dirs['time_6'])
    rr=np.random.default_rng(83601)
    for j in range(8):
        shuffled=delta[:,rr.permutation(h.shape[1])]
        torch.testing.assert_close(shuffled.norm(dim=1),delta.norm(dim=1))
        assess('matched_norm',output(model,h+shuffled,x),j)
write('ward_conflict.csv',rows)
for k in dict.fromkeys(q['method'] for q in rows):
    group=[q for q in rows if q['shift']==0 and q['method']==k]
    print(k, 'within1 range',min(q['within_hour'] for q in group),max(q['within_hour'] for q in group), 'mean',
          *[round(np.mean([r[key] for r in group]),3) for key in ['within_hour','within_hour_no_action_change','true_target_action_pct','within_hour_of_clock','within_hour_of_base','mean_abs_move','mean_abs_target_error']])
print('action changes',cross.sum())
