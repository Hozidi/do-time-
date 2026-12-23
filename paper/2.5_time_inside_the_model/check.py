"""Independent direct calculation of the cross-role result. Optional geometry diagnostic."""
import itertools
from finite import *
from interface import IDS
from independent import exact_rows
def layer(model,data,name):
    if name=='ward':return model.represent(data)[:,0]
    hid,res=data
    return (model.normalise(res+model.b(model.a(hid)))-model.centre)/model.scale
@torch.no_grad()
def compare(name,untrained):
    d=weights/name
    net=torch.load(d/'job/train.pt',map_location='cpu',weights_only=True)['network']
    torch.manual_seed(3139)
    if name=='ward':
        x=fields(design(),'cpu')
        m=WardPFN()
    else:
        x=cached(d,design(),'train')
        m=QwenAdapter(x,net['gamma'],net['eps'].item())
    if not untrained:m.load_state_dict(net)
    m.eval()
    h=layer(m,x,name)
    def pos(a,i,c):
        return IDS[(6,i,-1,c) if a==0 else (6,i,c,-1)]
    # Compare each cyclic order against permutations preserving before-noon membership.
    def cost(order):
        return np.mean([float((h[pos(a,i,c)]-h[pos(a,j,c)]).norm())
                for i,j in zip(order,order[1:]+order[:1]) for a in range(2) for c in range(6)])
    clocks=[cost(p+q) for p in itertools.permutations((0,1,2)) for q in itertools.permutations((3,4,5))]
    print(name,untrained,'cycles no longer than actual',sum(k<=clocks[0]+1e-6 for k in clocks),'/36')
    rows=[]
    for a,label in enumerate(['X','Y']):
        prob=exact_rows('main')[label]
        errs=[]
        correct=0
        centroids=torch.stack([h[[pos(1-a,i,c) for c in range(6)]].mean(0) for i in range(6)])
        classified=sum(int(torch.norm(centroids-h[pos(a,i,c)],dim=1).argmin()==i) for i,c in itertools.product(range(6),repeat=2))
        for i,j,c in itertools.product(range(6),repeat=3):
            if i==j or i//3!=j//3:continue
            idx=pos(a,i,c)
            edit=sum((h[pos(1-a,j,k)]-h[pos(1-a,i,k)])/5 for k in range(6) if k!=c)
            v=h[idx]+edit
            if name=='ward':v=torch.cat([v,x[idx,0]])
            logits=m.head(v).reshape(2,6,6)[int(i<3)]
            free=logits[:,c] if a==0 else logits[c,:]
            expect=prob[j,c]
            out=torch.softmax(free,0).numpy()
            correct+=int(out.argmax()==expect.argmax())
            errs.append(abs(out-expect).sum()*.5)
        print(name,untrained,label,classified,correct,round(float(np.mean(errs)),5))
        if not untrained:
            with (root/'finite_edits.csv').open() as f:
                r=next(row for row in csv.DictReader(f) if row['model']==name and row['free_display']==label and row['method']=='other_display')
            assert int(r['correct_mode'])==correct and abs(float(r['mean_TV'])-np.mean(errs))<1e-5
        rows.append(dict(model=name,fresh_head=untrained,free=label,centroid_correct=classified,mode_correct=correct,mean_TV=float(np.mean(errs)),
                         cycle_rank_including_ties=sum(k<=clocks[0]+1e-6 for k in clocks)))
    return rows
allrows=[]
for model in ['ward','qwen']:
    for untrained in [False,True]:
        allrows.extend(compare(model,untrained))
save('independent.csv',allrows)
