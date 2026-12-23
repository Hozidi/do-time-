"""CPU verification of predictions from downloaded weights. No fitting or network access."""
from pathlib import Path
import sys,hashlib
import torch
import numpy as np
from interface import PIN,BASE,dump,digest,ROOT,read
from agents import WardPFN,QwenAdapter,fields,masks,design
from gate import eligible
from transfer import domains
from check_results import check
def cached(folder,rows,name):
    items=[]
    for i in range(0,len(rows),20):
        key=hashlib.sha256(str((digest(ROOT/'SOURCE.sha256'),PIN,name,rows[i:i+20])).encode()).hexdigest()
        state=torch.load(folder/'frozen'/(key+'.pt'),map_location='cpu',weights_only=True)
        assert state['key']==key
        items.append(state)
    return tuple(torch.cat([item[k] for item in items]) for k in ('hidden','residual'))
@torch.no_grad()
def evaluate(folder):
    outcome=check(folder)
    f=folder/'job'
    state=torch.load(f/'train.pt',map_location='cpu',weights_only=True)
    assert state['step']==2400 and state['transition'].numel()==0
    ward=folder.name=='ward'
    def x(rows,stage):
        return fields(rows,'cpu') if ward else cached(folder,rows,stage)
    data=x(design(),'train')
    net=state['network']
    if ward:model=WardPFN()
    else:model=QwenAdapter(data,net['gamma'],net['eps'].item())
    model.load_state_dict(net)
    model.eval().requires_grad_(False)
    score=model(data).masked_fill(~masks('cpu'),-torch.inf).softmax(-1).reshape(-1,2,6,6).numpy()
    stored=np.load(f/'in_family_predictions.npz')['q']
    out=dict(in_family_max_difference=float(abs(score-stored).max()))
    if outcome['recovered']:
        eligible(f)
        for stage in ('pairs','novel'):
            ds=domains(stage)
            inputs=x([(p,s) for s in ds for p in BASE],stage)
            pred=model(inputs).softmax(-1).reshape(-1,7,2,6,6).numpy()
            stored=np.load(f/(stage+'_predictions.npz'))['q']
            out[stage]=dict(max_difference=float(abs(pred-stored).max()),
                changed_binary_actions=int(((pred[:,:,1]>pred[:,:,0])!=(stored[:,:,1]>stored[:,:,0])).sum()))
    return out
if __name__=='__main__':
    root=Path(sys.argv[1]);torch.set_num_threads(2)
    out={k:evaluate(root/k) for k in ('ward','qwen') if (root/k/'result.json').is_file()}
    print(out);dump(root/'replay.json',out)
