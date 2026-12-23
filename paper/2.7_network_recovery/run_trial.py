"""One final checkpoint for each model. Test inputs are first encoded after its gate."""
from pathlib import Path
import json,time,os,sys,hashlib
import torch,numpy as np
from agents import design,fields,FrozenPrefix
from interface import BASE,SEEN,MODEL,PIN,ROOT,plan,dump,read,digest
from simulator import examples
from training import fit,save_tensor
from gate import controls,gate,eligible
from transfer import domains,run

def check_source():
    if not __debug__:raise RuntimeError('Enable Python assertions')
    manifest=ROOT/'SOURCE.sha256'
    for row in manifest.read_text().splitlines():
        expected,name=row.split()
        if digest(ROOT/name)!=expected:raise RuntimeError('Source mismatch for '+name)
    plan()
    return digest(manifest)

def features(rows,kind,device,prefix,folder,name,commit):
    if kind=='ward':return fields(rows,device)
    chunks=[]
    last=time.monotonic()
    cache=folder/'frozen'
    cache.mkdir(exist_ok=True)
    code=check_source()
    for i in range(0,len(rows),20):
        subset=rows[i:i+20]
        key=hashlib.sha256(str((code,PIN,name,subset)).encode()).hexdigest()
        p=cache/(key+'.pt')
        if not p.exists():
            hidden,residual=prefix.batch(subset)
            save_tensor(p,dict(hidden=hidden.cpu(),residual=residual.cpu(),key=key))
            if time.monotonic()-last>210:commit();last=time.monotonic()
        got=torch.load(p,map_location='cpu',weights_only=True)
        if got['key']!=key:raise RuntimeError('Incorrect feature cache')
        chunks.append(got)
    commit()
    return tuple(torch.cat([c[k] for c in chunks]).to(device) for k in ('hidden','residual'))

def execute(root,kind,commit=lambda:None,device='cuda'):
    code=check_source()
    if kind not in ('qwen','ward'):raise ValueError(kind)
    folder=Path(root)/kind
    runroot=folder/'job'
    runroot.mkdir(parents=True,exist_ok=True)
    result=folder/'result.json'
    if result.exists():
        previous=read(result)
        if previous['source']!=code:raise RuntimeError('Job ID already belongs to a different trial')
        print('Returning completed job',kind,flush=True)
        return previous
    def phase(value):
        print(kind,value,flush=True)
        dump(folder/'progress.json',dict(kind=kind,stage=value,source=code,timestamp=time.time()))
        commit()
    phase('reference_controls')
    controls(folder)
    phase('training_prompts')
    counts=examples(840371)
    prefix=None if kind=='ward' else FrozenPrefix(device)
    inp=features(design(),kind,device,prefix,folder,'train',commit)
    phase('fit')
    model,op,z=fit(runroot,kind,840379 if kind=='qwen' else 840391,counts,inp,prefix,commit,code)
    fitted=(model,op,z[:295])
    pred={(0,0):z[:7],**{s:z[295+7*i:302+7*i] for i,s in enumerate(SEEN)}}
    def infer(m,unused,s):
        if m is not model or unused.numel()!=0:raise RuntimeError('Expected a direct policy')
        return pred[s]
    phase('identification')
    np.savez_compressed(runroot/'in_family_predictions.npz',q=z)
    g=gate(runroot,fitted,infer)
    commit()
    summary=dict(kind=kind,source=code,plan=plan(),data_seed=840371,seed=read(runroot/'fit.json')['seed'],
        recovered=g['passed'],recovery=g['readout'],worst_in_family_pp=100*g['worst_regret'],
        checkpoint=g['weights_hash'],held_out_evaluated=False)
    if kind=='qwen':summary.update(model=MODEL,revision=PIN)
    if g['passed']:
        for stage in ['pairs','novel']:
            eligible(runroot)
            if stage=='novel':
                pa=read(runroot/'pairs.json')
                if not pa['complete'] or pa['gate_hash']!=digest(runroot/'gate.json') or len(pa['rows'])!=4:
                    raise RuntimeError('Missing combinations')
            phase(stage)
            ds=domains(stage)
            batch=features([(p,s) for s in ds for p in BASE],kind,device,prefix,folder,stage,commit)
            with torch.no_grad():
                arr=model(batch).softmax(-1).cpu().numpy().astype(float).reshape(-1,7,2,6,6)
            pred.update(dict(zip(ds,arr)))
            np.savez_compressed(runroot/(stage+'_predictions.npz'),q=arr)
            outcome=run(runroot,stage,fitted,counts,infer)
            summary[stage]=outcome['summary']
            if stage=='novel':
                summary.update(singles=outcome['singles'],mixed=outcome['mixed'])
            commit()
        summary['held_out_evaluated']=True
    dump(result,summary)
    phase('finished')
    return summary
