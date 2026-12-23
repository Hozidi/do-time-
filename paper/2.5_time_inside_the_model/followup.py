"""Post hoc. Fit hidden-state patterns from calibration wards and swap on new matched observations."""
from ward import *
def fourier(t):
    return np.column_stack([phase(j*t) for j in (1,2,3)])
def patterns(H):
    # Isolate the within-time effects and main effects of the seven ward conditions.
    F=fourier(train)
    G=np.repeat(np.eye(7),2000,axis=0)
    basis=np.column_stack([F,G])
    beta=np.linalg.lstsq(basis,H.numpy(),rcond=None)[0]
    linear,_=fit(H,phase(train))
    def Q(x):return torch.from_numpy(np.linalg.qr(x)[0]).float()
    R=np.random.default_rng(2803)
    return dict(read_plane=Q(linear),time_2=Q(beta[:2].T),time_6=Q(beta[:6].T),fault_6=Q((beta[7:]-beta[6]).T),
        random_6=Q(R.normal(size=(128,6))))
def fresh():
    rng=np.random.default_rng(360941)
    n=4000
    base=w.sample(n,w.TEST_REGIMES[0],rng)
    t=rng.uniform(0,24,n)
    out={}
    for design in ('normal','same_clock','same_time'):
        group=[]
        for d in [3.,-3.]:
            L=w3.rebuild(base,t,srv=d if design=='same_clock' else 0.)
            if design=='normal':J=w3.rebuild(base,t+d)
            elif design=='same_clock':J=w3.rebuild(base,t+d,body=-d)
            else:J=w3.rebuild(base,t,srv=d)
            x,y=[torch.from_numpy(p.features(s)).reshape(-1,25,p.n_features()) for s in (L,J)]
            if design=='same_clock':
                assert torch.equal(x[:,:,:8*w.R],y[:,:,:8*w.R])
                assert torch.equal(x[:,:,9*w.R+1:],y[:,:,9*w.R+1:])
            group.append((x,y))
        out[design]=(torch.cat([g[0] for g in group]),torch.cat([g[1] for g in group]),np.repeat([1.,-1.],n),np.tile(t,2))
    return out
def main():
    cases=fresh()
    rows=[]
    for path in sorted(repo.glob('checkpoints/any_source_can_shift/*/state.pt'),key=lambda x:('_seed' in str(x),str(x))):
        meta=json.loads(path.with_name('result.json').read_text())
        if meta['arm'] not in ('sources','breaks from 1 hour'):continue
        model=p.build_model()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        model.eval()
        dirs=patterns(features(model,A))
        for design,(x,y,orient,start) in cases.items():
            h0,h1=[features(model,z) for z in (x,y)]
            before,action0=output(model,h0,x)
            target,action1=output(model,h1,y)
            same=w.in_window(start)==w.in_window(start+3*orient)
            def score(kind,z):
                estimate,act=z
                dt=w.circ(estimate-before)*orient
                rows.append(dict(model=path.parent.name,condition=design,edit=kind,n=len(dt),
                    mean_shift_hours=dt.mean(),median_shift_hours=np.median(dt),mean_abs_change=np.abs(dt).mean(),
                    same_action_mean_shift_hours=dt[same].mean(),mean_abs_error_to_donor=np.abs(w.circ(estimate-target)).mean(),
                    within_one_hour_pct=100*np.mean(np.abs(w.circ(estimate-target))<1)))
            score('target_input',(target,action1))
            score('full_hidden',output(model,h1,x))
            score('raw_only',output(model,h0,y))
            for k,U in dirs.items():
                h=h0+((h1-h0)@U)@U.T
                score(k,output(model,h,x))
    write('ward_followup.csv',rows)
    for condition in cases:
        for edit in dict.fromkeys(q['edit'] for q in rows):
            a=[q for q in rows if q['condition']==condition and q['edit']==edit]
            print(condition,edit,*[round(np.mean([q[k] for q in a]),3) for k in ['mean_shift_hours','same_action_mean_shift_hours','mean_abs_error_to_donor','within_one_hour_pct']])
if __name__=='__main__':main()
