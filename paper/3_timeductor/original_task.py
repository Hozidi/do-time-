"""Optional post-hoc repair on the original clock setting. Only the 5 familiar policies feed the new model."""
from pathlib import Path
import sys,csv,json,numpy as np,torch
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'core'))
from interface import SEEN
from bridge import decision_callback,extract_joint,joint_scores
from gate import actions,truth_scores,risks
from transfer import domains
torch.set_num_threads(1)
torch.manual_seed(0)
def train(source):
    z=np.load(root/'inputs'/(source+'.npz'))['familiar']
    channels=np.load(root/'inputs'/(source+'_channels.npz'))
    base=channels['p'][:,None]*channels['e']
    known={(0,0):z[:7],**{s:z[295+7*i:302+7*i] for i,s in enumerate(SEEN)}}
    ask=decision_callback(known.__getitem__)
    target=np.stack([extract_joint(ask,s)[0] for s in SEEN])
    # Train eight state updates. Each action can potentially affect either or both displays.
    goal=torch.tensor(target,dtype=torch.float64)
    initial=torch.tensor(base.reshape(6,6,6),dtype=torch.float64)
    q=torch.nn.Parameter(torch.zeros(4,2,6,6,dtype=torch.float64))
    opt=torch.optim.Adam([q],lr=.14)
    for _ in range(850):
        maps=q.softmax(-1)
        pred=maps[:,0].transpose(-1,-2)[:,None]@initial@maps[:,1,None]
        loss=-(goal*pred.clamp_min(1e-12).log()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return initial.numpy(),q.detach().softmax(-1).numpy()
def apply(base,maps,s):
    joint=base.copy()
    for i,v in enumerate(s):
        if v==0:continue
        symbol=tuple(int(np.sign(v)) if k==i else 0 for k in (0,1))
        left,right=maps[SEEN.index(symbol)]
        for _ in range(abs(v)):
            joint=left.T@joint@right
    return joint_scores(joint)
def main():
    verified=json.loads((root/'recovery.json').read_text())
    frozen={}
    for key,check in verified.items():
        assert check['passed'] and check['familiar_max_excess']<.03
        frozen[key]=train(key)
        np.savez_compressed(root/'models'/('pulse_'+key+'.npz'),base=frozen[key][0],maps=frozen[key][1])
    analysis=[]
    for stage in ['familiar','pairs','novel']:
        settings=[(0,0),*SEEN] if stage=='familiar' else domains(stage)
        for source,(base,maps) in frozen.items():
            gaps=[]
            for s in settings:
                estimates=apply(base,maps,s)
                optimal=truth_scores(s)
                loss=risks(optimal,actions(estimates))
                floor=risks(optimal,actions(optimal))
                gaps.append(100*(loss-floor).max())
                analysis.append(dict(stage=stage,source=source,x=s[0],y=s[1],passed=int(gaps[-1]<3),
                                     mean_error_pct=loss.mean()*100,optimal_pct=floor.mean()*100,
                                     max_excess_pp=gaps[-1]))
            print(stage,source,sum(g<3 for g in gaps),len(gaps),max(gaps))
            if stage=='familiar':assert max(gaps)<3
    with (root/'pulse_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(analysis[0]))
        writer.writeheader()
        writer.writerows(analysis)
if __name__=='__main__':main()
