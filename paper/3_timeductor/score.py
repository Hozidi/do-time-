from pathlib import Path
import itertools,csv,json,hashlib
import numpy as np
from device import devices,P,E
from learn import forecast
root=Path(__file__).resolve().parent
def sequences():
    yield 'familiar',[(1,),(2,)]
    yield 'combinations',[s for k in (2,3) for s in itertools.product((1,2),repeat=k)]
    yield 'new_gap',[(d,) for d in (3,4,5)]+[s for s in itertools.product(range(1,6),repeat=2) if max(s)>2]
def actual(seq):
    w,r=devices()
    z=np.eye(6)
    for delay in seq:
        for _ in range(delay):z=z@w
        z=z@r
    joint=(P[:,None]*z)@E
    return joint[:,(np.arange(6)-sum(seq))%6,:]
queries=np.vstack([np.eye(6),np.arange(6)<3])
def risks(true,estimated):
    yes=queries@true
    no=(1-queries)@true
    act=(2*queries-1)@estimated>0
    loss=np.where(act,no,yes).sum(-1)
    floor=np.minimum(yes,no).sum(-1)
    return loss,floor
def load():
    contents=json.loads((root/'frozen.json').read_text())
    assert len(contents)==18
    models={}
    for key,h in contents.items():
        p=root/'models'/(key+'.npz')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        models[key]=dict(np.load(p))
    return models
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def main():
    models=load()
    bysetting=[]
    summary=[]
    dyn=[]
    W,R=devices()
    for key,m in models.items():
        for i in range(len(W)):
            val=lambda mat:np.abs(mat[i]).sum(1).max()/2
            dyn.append(dict(key=key,device=i,wait_max_tv=val(m['wait']-W),read_max_tv=val(m['read']-R)))
    write('dynamic_recovery.csv',dyn)
    for block,schedules in sequences():
        truth=[actual(seq) for seq in schedules]
        for key,m in models.items():
            source,N,model=key.split('_',2)
            for mode in (['recurrent','time','reads','lookup'] if model=='solve' else ['recurrent']):
                method=model if mode=='recurrent' else mode
                losses=[]
                excess=[]
                for true,seq in zip(truth,schedules):
                    estimated=forecast(m,seq,mode)
                    np.testing.assert_allclose(estimated.sum((1,2)),1.,atol=1e-12)
                    loss,floor=risks(true,estimated)
                    gap=loss-floor
                    losses.append(loss)
                    excess.append(gap)
                    for i,z in enumerate(gap):
                        bysetting.append(dict(source=source,N=N,method=method,block=block,
                                schedule='-'.join(map(str,seq)),pair=i//2,variant=i%2,mean_error=loss[i].mean(),optimal=floor[i].mean(),
                                worst_excess=z.max(),passed=int(z.max()<.03)))
                gap=np.stack(excess)
                good=gap.max(-1)<.03
                row=dict(source=source,N=N,method=method,block=block,passed=good.sum(),total=good.size,
                     pass_pct=100*good.mean(),all_schedules_per_device=good.all(0).sum(),both_devices_every_schedule=good.all(0).reshape(-1,2).all(1).sum(),
                     error_pct=100*np.mean(losses),optimal_pct=100*(np.mean(losses)-gap.mean()),mean_excess_pp=100*gap.mean(),worst_excess_pp=100*gap.max())
                summary.append(row)
                if block!='familiar' and source=='Ward':
                    print(N,method,block,round(row['pass_pct'],2),round(row['error_pct'],2),round(row['mean_excess_pp'],3))
        write('summary.csv',summary)
    write('by_setting.csv',bysetting)
if __name__=='__main__':main()
