"""Check the post-hoc original-task result from frozen matrices and a separate exact simulator."""
import csv,numpy as np,sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'core'))
from independent import enumerate_law
with (root/'pulse_results.csv').open() as f:rows=list(csv.DictReader(f))
for name in ['Ward','Qwen32','Counts']:
    sub=[r for r in rows if r['source']==name]
    frozen=np.load(root/'models'/('pulse_'+name+'.npz'))
    maps=frozen['maps']
    np.testing.assert_allclose(maps.sum(-1),1.)
    assert len(set((z['x'],z['y']) for z in sub))==36
    for row in sub:
        a,b=int(row['x']),int(row['y'])
        U=maps[0 if a>0 else 1]
        V=maps[2 if b>0 else 3]
        left,right=[np.linalg.matrix_power(U[k],abs(a))@np.linalg.matrix_power(V[k],abs(b)) for k in [0,1]]
        z=np.einsum('tij,ix,jy->txy',frozen['base'],left,right)
        positive=np.concatenate([z,z[:3].sum(0,keepdims=True)])
        yes=2*positive>z.sum(0)
        truth=enumerate_law((a,b))
        risk=np.where(yes,truth[:,0],truth[:,1]).sum((1,2))
        bayes=truth.min(1).sum((1,2))
        assert np.isclose(float(row['max_excess_pp']),100*(risk-bayes).max(),atol=1e-9)
        assert (risk-bayes).max()<.03
    print(name,'independent action replay passed, all 36 settings')
