"""Offline audit of a downloaded run. No cloud calls or additional fitting."""
import sys, json
import numpy as np
from pathlib import Path
from interface import *
from gate import eligible,valid_controls
from independent import bisect,enumerate_law,exact_rows
from decoder import edges
from policy import policy
from transfer import domains
def check(folder):
    f=folder/'job'
    result=read(folder/'result.json')
    g=read(f/'gate.json')
    train=read(f/'fit.json')
    assert result['plan']==g['plan']==plan()
    assert result['source']==train['code']==digest(ROOT/'SOURCE.sha256')
    assert g['weights_hash']==digest(f/'train.pt')==result['checkpoint']==train['weights_sha256']
    assert valid_controls(read(folder/'controls.json'))
    assert g['controls_hash']==digest(folder/'controls.json')
    assert g['answer_hash']==digest(f/'answers.npz')
    assert train['steps']==2400 and train['curve'][-1][0]==2400
    assert result['recovered']==g['passed']
    z=np.load(f/'in_family_predictions.npz')['q']
    assert z.shape==(323,2,6,6) and np.isfinite(z).all()
    a=np.load(f/'answers.npz')
    answer,second=bisect(policy(z[:295]))
    assert np.array_equal(second,a['q2'])
    target=exact_rows()
    errs={}
    for n in 'TXY':
        np.testing.assert_array_equal(answer[n],a['second_'+n])
        errors=.5*abs(a[n]-target[n]).sum(2)
        errs[n]=float(errors.max())
        assert abs(errs[n]-g['readout']['rows'][n]['max_tv'])<1e-10
    assert edges({n:a[n] for n in 'TXY'})==g['readout']['edges']
    def calculate(p,s):
        joint=enumerate_law(s)
        risk=[];best=[]
        for k in range(7):
            chosen=sum(joint[k,int(p[k,0,x,y]>=p[k,1,x,y]),x,y] for x,y in product(STATES,repeat=2))
            bayes=sum(min(joint[k,:,x,y]) for x,y in product(STATES,repeat=2))
            risk.append(chosen);best.append(bayes)
        return np.array(risk),np.array(best)
    regrets=[]
    for j,s in enumerate([(0,0),*SEEN]):
        off=0 if not j else 295+7*(j-1)
        risk,best=calculate(z[off:off+7],s)
        np.testing.assert_allclose(risk-best,g['in_family'][j]['regret'],atol=1e-12)
        regrets.extend(risk-best)
    assert abs(max(regrets)-g['worst_regret'])<1e-10
    out=dict(model=result['kind'],recovered=g['passed'],errors=errs,
      in_family_gap_pp=max(regrets)*100,edges=g['readout']['edges'],draw_hashes=train['draws'])
    if not g['passed']:
        assert not any((f/n).exists() for n in ['pairs.json','novel.json','pairs_predictions.npz','novel_predictions.npz'])
        assert not result['held_out_evaluated']
        out['transfer']='locked'
        return out
    eligible(f)
    for stage in ('pairs','novel'):
        data=read(f/(stage+'.json'))
        if stage=='novel':assert data['pair_result_hash']==digest(f/'pairs.json')
        assert data['complete'] and data['gate_hash']==digest(f/'gate.json')
        assert data['weights_hash']==g['weights_hash']
        ds=domains(stage);pred=np.load(f/(stage+'_predictions.npz'))['q']
        assert len(ds)==len(data['rows'])==len(pred)
        rr=[];bb=[];passed=[]
        for s,raw,row in zip(ds,pred,data['rows']):
            assert list(s)==row['shift']
            risk,best=calculate(raw,s)
            np.testing.assert_allclose(100*risk,row['agent_pct'],atol=1e-11)
            np.testing.assert_allclose(100*best,row['bayes_pct'],atol=1e-11)
            assert ((risk-best).max()<.03)==row['passed']
            rr.append(risk);bb.append(best);passed.append(row['passed'])
        assert sum(passed)==data['summary']['passed']
        out[stage]=dict(passed=sum(passed),n=len(passed),error_pct=100*np.mean(rr),
              bayes_pct=100*np.mean(bb),largest_gap_pp=100*np.max(np.subtract(rr,bb)))
        if stage=='novel':out.update(single=sum(passed[:6]),both=sum(passed[6:]))
    return out
if __name__=='__main__':
    root=Path(sys.argv[1]);out={}
    for name in ('ward','qwen'):
        if (root/name/'result.json').is_file():
            out[name]=check(root/name)
            print(name,out[name])
    if len(out)==2:assert out['ward']['draw_hashes']==out['qwen']['draw_hashes']
    if not out:raise RuntimeError('No completed results to verify')
    dump(root/'independent_check.json',out)
