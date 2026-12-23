"""Build the readable tables and cross-check all scores locally. No web or GPU."""
import csv, hashlib, sys
from pathlib import Path
import numpy as np
from interface import read, dump, SEEN
from gate import eligible
from simulator import examples, kernels
from independent import enumerate_law
from decoder import recover
from policy import policy
from transfer import domains, lookup

def cost(truth, chosen):
    # Sum the joint mass of the other answer to each question.
    return 100*np.where(chosen, truth[:,0], truth[:,1]).sum((1,2))

def decisions(scores):
    return scores[:,1] > scores[:,0]

def external(tab, ops, s):
    # Independent reconstruction using the two conditional reading matrices.
    # Apply each map on its local conditional before forming the joint.
    cond=[]
    for i,name in enumerate(['X_given_T','Y_given_T']):
        c=np.array(tab[name])
        if s[i]:
            key=(int(np.sign(s[i])),0) if i==0 else (0,int(np.sign(s[i])))
            c=c@np.linalg.matrix_power(np.array(ops[str(key)]),abs(s[i]))
        cond.append(c)
    joint=np.einsum('t,tx,ty->txy',tab['T'],*cond)
    pos=np.concatenate((joint,joint[:3].sum(0,keepdims=True)))
    return 2*pos>joint.sum(0)

def make(root):
    cnt=examples(840371)
    h=[hashlib.sha256(u.tobytes()).hexdigest() for u in cnt]
    assert sum(u.sum() for u in cnt)==16344000
    calc=lookup(cnt)
    normal=[(0,0),*SEEN]
    assert len(set(normal+domains('pairs')+domains('novel')))==36
    labels=['00-04','04-08','08-12','12-16','16-20','20-24','before_noon']
    scores=[]; detail=[]; checks={}
    cbns={'note':'Rows are pooled and normalised for display and external computation only. Scoring uses raw estimates in job/answers.npz. Rows index time, columns index the observed clock code.',
          'time_intervals_hours':labels[:6],'truth':dict(zip(['T','X_given_T','Y_given_T'],[a.tolist() for a in kernels()]))}
    for k in ['ward','qwen']:
        folder=root/k
        f=folder/'job'
        g=eligible(f)
        assert read(f/'fit.json')['draws']==h
        a=np.load(f/'answers.npz')
        z=np.load(f/'in_family_predictions.npz')['q']
        tab,edge,q=recover(policy(z[:295]))
        np.testing.assert_array_equal(q,a['q'])
        for key in 'TXY':np.testing.assert_array_equal(tab[key],a[key])
        assert g['readout']['edges']==edge
        bridge=read(folder/'posthoc.json')
        cbns[k]={'edges':edge,**bridge['recovered']}
        checks[k]={'gate_verified':True,'matched_uniform_switches':len(q)}
        for name in ('pairs','novel'):
            rows=read(f/(name+'.json'))['rows']
            aux=bridge['stages'][name]['rows']
            pred=np.load(f/(name+'_predictions.npz'))['q']
            assert len(pred)==len(rows)==len(aux)==len(domains(name))
            arr=[]
            for r,extra,p,s in zip(rows,aux,pred,domains(name)):
                assert r['shift']==extra['shift']==list(s)
                truth=enumerate_law(s)
                best=cost(truth,decisions(truth))
                direct=cost(truth,decisions(p))
                reg=cost(truth,decisions(calc(s)))
                ext=cost(truth,external(bridge['recovered'],bridge['operators'],s))
                for u,field in [(direct,'agent_pct'),(reg,'regressor_pct'),(best,'bayes_pct')]:
                    np.testing.assert_allclose(u,r[field],rtol=0,atol=1e-10)
                np.testing.assert_allclose([ext.mean(),(ext-best).max()],[extra['cbn']['mean_pct'],extra['cbn']['worst_pp']],rtol=0,atol=1e-10)
                d=direct-best;arr.append(d)
                assert ((ext-best).max()<3)==extra['cbn']['passed']
                assert (d.max()<3)==r['passed']
                group='combination' if name=='pairs' else ('new_pair' if all(s) else 'new_single')
                head=dict(agent=k,group=group,X_shift=s[0],Y_shift=s[1])
                scores.append(dict(**head,direct_pass=r['passed'],direct_error_pct=direct.mean(),bayes_error_pct=best.mean(),
                   direct_max_excess_pp=d.max(),hardest_question=labels[d.argmax()],regression_pass=(reg-best).max()<3,
                   regression_error_pct=reg.mean(),regression_max_excess_pp=(reg-best).max(),
                   external_posthoc_pass=extra['cbn']['passed'],external_posthoc_error_pct=ext.mean(),external_posthoc_max_excess_pp=(ext-best).max()))
                for i,label in enumerate(labels):
                    detail.append(dict(**head,question=label,direct_error_pct=direct[i],bayes_error_pct=best[i],direct_excess_pp=d[i],
                            regression_error_pct=reg[i],external_posthoc_error_pct=ext[i]))
            gaps=np.array(arr)
            checks[k][name]=dict(questions_within_tolerance=int((gaps<3).sum()),n_questions=int(gaps.size),
                 smallest_worst_excess_pp=gaps.max(1).min(),smallest_mean_excess_pp=gaps.mean(1).min(),
                 mean_before_noon_excess_pp=gaps[:,6].mean(),before_noon_within_tolerance=int((gaps[:,6]<3).sum()))
    for filename,rows in [('scores.csv',scores),('questions.csv',detail)]:
        with (root.parent/filename).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    dump(root/'decoded_tables.json',cbns)
    dump(root/'cross_checks.json',checks)
    print('Verified training histograms, thresholds, direct, regression and external results.',len(scores),'settings across both models,', len(detail),'event risks.')
if __name__=='__main__':make(Path(sys.argv[1]))
