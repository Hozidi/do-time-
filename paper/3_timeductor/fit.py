"""Freezes all fits and writes hashes without scoring a transfer sequence."""
from pathlib import Path
import hashlib,json
import numpy as np
from device import calibrate
from learn import factors,train
root=Path(__file__).resolve().parent
out=root/'models'
out.mkdir(exist_ok=True)
def fits():
    verified=json.loads((root/'recovery.json').read_text())
    assert len(verified)==3 and all(x['passed'] and x['familiar_max_excess']<.03 and x['queries']==648 for x in verified.values())
    manifest={}
    def save(name,m):
        file=out/(name+'.npz')
        np.savez_compressed(file,**m)
        manifest[name]=hashlib.sha256(file.read_bytes()).hexdigest()
    for N in [120000,5000]:
        obs=calibrate(N)
        for source in verified:
            a=np.load(root/'inputs'/(source+'_channels.npz'))
            for prefix in ('','free_'):
                p,e=a[prefix+'p'],a[prefix+'e']
                model=dict(p=p,e=e,**factors(e,obs))
                save(f'{source}_{N}_{prefix}solve',model)
                if not prefix:
                    w,r=train(model['one'],model['two'])
                    save(f'{source}_{N}_trained',dict(model,wait=w,read=r))
            print('Frozen',source,N,flush=True)
    (root/'frozen.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':fits()
