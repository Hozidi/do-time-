"""The same question in the small clock world of Section 2.7. Needs checkpoints/two_clocks."""
from pathlib import Path
import json,sys,csv
root=Path(__file__).resolve().parent
base=root.parent/'2.7_network_recovery'                      # the code of the two agents
weights=root.parents[1]/'checkpoints'/'two_clocks'          # their saved weights and answers
sys.path.insert(0,str(base))
import torch,numpy as np
from agents import WardPFN,QwenAdapter,fields,design,masks
from interface import BASE,SEEN,PLANS,XFREE,YFREE
from replay import cached
from gate import truth_scores
from simulator import kernels
torch.set_num_threads(2)
def save(name,rows):
    with (root/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
prior,ax,ay=kernels()
posterior=[]
edits=[]
decoded=[]
@torch.no_grad()
def test(name):
    d=weights/name
    state=torch.load(d/'job/train.pt',map_location='cpu',weights_only=True)['network']
    if name=='ward':
        model=WardPFN()
        x=fields(design(),'cpu')
    else:
        x=cached(d,design(),'train')
        model=QwenAdapter(x,state['gamma'],state['eps'].item())
    model.load_state_dict(state)
    model.eval()
    h=[]
    hook=model.head.register_forward_pre_hook(lambda mod,args:h.append(args[0].clone()))
    all_logits=model(x)
    hook.remove()
    raw=h[0]
    full=raw[:,:128] if name=='ward' else raw
    valid=masks('cpu')
    scores=all_logits.masked_fill(~valid,-torch.inf).softmax(-1).reshape(-1,2,6,6).double().numpy()
    assert np.abs(scores-np.load(d/'job/in_family_predictions.npz')['q']).max()<.0001
    for s in [(0,0),*SEEN]:
        ids=[design().index((row,s)) for row in BASE]
        truth=truth_scores(s)
        joint=truth[:6,1]
        marginal=joint.sum(0)
        prob=joint/marginal[None]
        yes=scores[ids[:6],1]/scores[ids[:6]].sum(1)
        belief=yes/yes.sum(0,keepdims=True)
        agreement=joint.reshape(6,-1)[belief.reshape(6,-1).argmax(0),np.arange(36)].sum()
        posterior.append(dict(model=name,shift_x=s[0],shift_y=s[1],MAP_accuracy=agreement,
                              Bayes=joint.max(0).sum(),no_readings=prior.max(),weighted_TV=(.5*abs(belief-prob).sum(0)*marginal).sum(),
                              nonunit_mass=np.sum(marginal*abs(yes.sum(0)-1))))
    # h[side, assigned time, clamped symbol, coordinate]
    indices=torch.tensor([[PLANS.index(p) for p in prompts] for prompts in (XFREE,YFREE)]).reshape(2,6,6)
    hs=full[indices]
    triples=[(t,u,c) for t in range(6) for u in range(6) if t!=u and t//3==u//3 for c in range(6)]
    t,u,c=torch.tensor(triples).T
    wrong=3+9*(t//3)-t-u
    assert torch.all((wrong//3==t//3)&(wrong!=u)&(wrong!=t))
    rng=np.random.default_rng(7419)
    for side,a in enumerate((ax,ay)):
        role='X' if side==0 else 'Y'
        src=hs[1-side]
        dst=hs[side]
        v=dst[t,c]
        keep=valid[indices[side,t,c]]
        assert torch.equal(keep,valid[indices[side,u,c]])
        assert torch.all(keep.sum(1)==6)
        def decode(z):
            if name=='ward':
                z=torch.cat([z,raw[indices[side,t,c],128:]],1)
            return model.head(z)[keep].reshape(len(t),6).softmax(1).double().numpy()
        def delta(H,time):
            D=H[time]-H[t]
            return (D.sum(1)-D[torch.arange(len(c)),c])/5
        diff=delta(src,u)
        target=a[u.numpy()]
        def score(kind,edited,trial=0):
            output=decode(edited)
            tv=.5*abs(output-target).sum(1)
            best=output.argmax(1)==target.argmax(1)
            edits.append(dict(model=name,free_display=role,method=kind,replicate=trial,trials=len(t),
                           correct_mode=int(best.sum()),mean_TV=float(tv.mean()),below_035=int((tv<.035).sum())))
        score('base',v)
        score('destination',dst[u,c])
        score('same_display',v+delta(dst,u))
        score('other_display',v+diff)
        score('wrong_time',v+delta(src,wrong))
        for trial in range(16):
            score('random_coordinates',v+diff[:,rng.permutation(diff.shape[1])],trial)
        # Centroid comparison, label and context average used only from opposite role.
        bary=src.double().mean(1)
        y=dst.flatten(0,1).double()
        predicted=torch.cdist(y,bary).argmin(1)
        decoded.append(dict(model=name,free_display=role,correct=int((predicted==torch.arange(6).repeat_interleave(6)).sum()),n=36))
if __name__=='__main__':
    for name in ['ward','qwen']:test(name)
    save('finite_posteriors.csv',posterior)
    save('finite_edits.csv',edits)
    save('centroids.csv',decoded)
    print(decoded)
    for model in ['ward','qwen']:
        for k in ['MAP_accuracy','Bayes','weighted_TV','nonunit_mass']:
            print(model,k,np.mean([r[k] for r in posterior if r['model']==model]))
        for kind in dict.fromkeys(z['method'] for z in edits):
            r=[z for z in edits if z['model']==model and z['method']==kind]
            print(model,kind,np.mean([x['correct_mode'] for x in r])/72,np.mean([x['mean_TV'] for x in r]),np.mean([x['below_035'] for x in r])/72)
