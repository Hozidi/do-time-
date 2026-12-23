from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'core'))
from gate import evaluate,actions,risks,bisect,recover,policy
from independent import enumerate_law
from bridge import decision_callback,extract_joint
def normalize(a):
    assert a.min()>=0
    return a/a.sum(-1,keepdims=True)
def check(name):
    raw=np.load(root/'inputs'/(name+'.npz'))
    z=raw['familiar']
    assert z.shape==(323,2,6,6)
    ask=policy(z[:295])
    dec=recover(ask)
    np.testing.assert_array_equal(raw['switch'],dec[2])
    for n in 'TXY':np.testing.assert_array_equal(raw[n],dec[0][n])
    stats=evaluate(dec,bisect(ask))
    assert stats['passed'] and stats['edges']==['T->X','T->Y']
    known={(0,0):z[:7],**{s:z[295+7*i:302+7*i] for i,s in enumerate([(1,0),(-1,0),(0,1),(0,-1)])}}
    familiar=[]
    for s,v in known.items():
        truth=enumerate_law(s)
        familiar.extend((risks(truth,actions(v))-risks(truth,actions(truth))).tolist())
    assert len(familiar)==35 and max(familiar)<.03
    tab=dec[0]
    p=normalize(tab['T'].mean((0,1)))
    a=normalize(tab['X'].mean(1))
    b=normalize(tab['Y'].mean(1))
    e=(a[:,:,None]*b[:,None,:]).reshape(6,-1)
    j,_=extract_joint(decision_callback(known.__getitem__),(0,0))
    joint=j.reshape(6,36)
    assert np.linalg.matrix_rank(e)==6
    stats['familiar_max_excess']=max(familiar)
    stats['channel_condition']=float(np.linalg.cond(e))
    return (p,e),(joint.sum(1),normalize(joint)),stats
if __name__=='__main__':
    out={}
    for name in ['Ward','Qwen32','Counts']:
        (p,e),(q,h),stats=check(name)
        out[name]=stats
        np.savez(root/'inputs'/(name+'_channels.npz'),p=p,e=e,free_p=q,free_e=h)
        print(name,stats['passed'],stats['channel_condition'],stats['familiar_max_excess'],flush=True)
    (root/'recovery.json').write_text(json.dumps(out,indent=2)+'\n')
