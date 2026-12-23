"""Shared empirical objective, resume checks and evaluation of the final weights."""
import hashlib,os,time
import torch
from agents import QwenAdapter,WardPFN,masks
from interface import PLANS,RATES,plan,dump,digest

def save_tensor(file,obj):
    temp=file.with_suffix('.tmp')
    torch.save(obj,temp)
    os.replace(temp,file)

def fit(folder,kind,seed,counts,inputs,prefix,commit,code_hash,steps=2400,cut=None):
    device=inputs.device if kind=='ward' else inputs[0].device
    torch.manual_seed(seed)
    if kind=='ward':
        net=WardPFN().to(device)
        groups=[dict(params=net.parameters(),lr=.0008)]
    else:
        net=QwenAdapter(inputs,prefix.gamma,prefix.eps).to(device)
        groups=[dict(params=net.head.parameters(),lr=.002),
          dict(params=list(net.a.parameters())+list(net.b.parameters()),lr=.00007)]
    ident=dict(kind=kind,seed=seed,plan=plan(),code=code_hash,steps=steps,
        draws=[hashlib.sha256(a.tobytes()).hexdigest() for a in counts],
        features=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in ([inputs] if kind=='ward' else inputs)])
    opt=torch.optim.Adam(groups)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1.e-6)
    label=torch.tensor([p[0] for p in PLANS[7:]],device=device)
    valid=masks(device)
    rates=torch.tensor(RATES,device=device)[None,:,None]
    base,mix,single=[torch.as_tensor(n/n.sum(-1,keepdims=True),dtype=torch.float32,device=device) for n in counts]
    def ce(hist,pr):
        return -(hist*pr.clamp_min(1.e-16).log()).sum(-1).mean()
    curve=[];start=0
    ck=folder/'train.pt'
    if ck.exists():
        st=torch.load(ck,map_location=device,weights_only=True)
        if st['identity']!=ident:raise RuntimeError('Mismatched data, architecture or protocol')
        net.load_state_dict(st['network'])
        opt.load_state_dict(st['optimizer']);sched.load_state_dict(st['schedule'])
        start=st['step'];curve=st['curve']
        print('Resume step',start,flush=True)
    last=time.monotonic()
    for it in range(start,steps):
        opt.zero_grad(set_to_none=True)
        logits=net(inputs)
        q=logits.masked_fill(~valid,-torch.inf).softmax(-1)
        trial=q[7:295,None,:]*rates+q[label,None,:]*(1-rates)
        loss=ce(base,q[:7])+ce(mix,trial)+ce(single,q[295:].reshape(4,7,72))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        step=it+1
        if step in (1,50,steps) or step%200==0:
            curve.append([step,loss.item()])
            print(kind,'step',step,'loss',loss.item(),flush=True)
        if step%400==0 or step==steps or step==cut or time.monotonic()-last>=210:
            save_tensor(ck,dict(identity=ident,step=step,curve=curve,network=net.state_dict(),
                transition=torch.empty(0),optimizer=opt.state_dict(),schedule=sched.state_dict()))
            commit();last=time.monotonic()
            if step==cut:return None
    net.eval().requires_grad_(False)
    adapter_norm=None if kind=='ward' else (net.b.weight@net.a.weight).norm().item()
    if adapter_norm is not None and not (adapter_norm>0 and adapter_norm<float('inf')):raise RuntimeError('No trained adapter')
    with torch.no_grad():
        train_q=net(inputs).masked_fill(~valid,-torch.inf).softmax(-1)
        if not torch.isfinite(train_q).all():raise RuntimeError('Invalid neural scores')
    dump(folder/'fit.json',dict(**ident,adapter_norm=adapter_norm,curve=curve,weights_sha256=digest(ck)))
    commit()
    return net,torch.empty(0),train_q.cpu().numpy().astype(float).reshape(-1,2,6,6)
