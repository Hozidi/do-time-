"""Direct signed-prompt readers. Neither architecture contains a shift operator."""
import numpy as np
import torch
from torch import nn
from interface import BASE,PLANS,SEEN,MODEL,PIN,prompt,support

def design():
    return [(p,(0,0)) for p in PLANS]+[(p,s) for s in SEEN for p in BASE]

def strings(rows):
    return [prompt(p)+f' A{s[0]:+d} B{s[1]:+d}' for p,s in rows]

def masks(device):
    valid=np.concatenate([support(),np.ones((28,72),dtype=bool)])
    return torch.as_tensor(valid,device=device)

# Adapted from causal_worlds/time_of_day_pfn.py, build_model. A single
# intervention description is a set of six typed fields. The first field
# carries the event question. The two offset fields carry raw signed numbers.
class WardPFN(nn.Module):
    def __init__(self,d=128,layers=4,heads=4,ff=256):
        super().__init__()
        width=15
        self.enc=nn.Sequential(nn.Linear(width,d),nn.GELU(),nn.Linear(d,d))
        layer=nn.TransformerEncoderLayer(d,heads,ff,dropout=0.,batch_first=True,norm_first=True,activation="gelu")
        self.backbone=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Sequential(nn.Linear(d+width,2*d),nn.GELU(),nn.Linear(2*d,72))
    def represent(self,x):
        return self.norm(self.backbone(self.enc(x)))
    def forward(self,x):
        return self.head(torch.cat([self.represent(x)[:,0],x[:,0]],-1))
def fields(rows,device):
    x=np.zeros((len(rows),6,15),np.float32)
    x[:,:,:6]=np.eye(6)
    for i,(p,s) in enumerate(rows):
        for j,v in enumerate(p):x[i,j,6+v+1]=1
        x[i,4:,14]=s
    return torch.as_tensor(x,device=device)

class QwenAdapter(nn.Module):
    def __init__(self,train_input,gamma,eps):
        super().__init__()
        hidden,residual=train_input
        width=residual.shape[1]
        self.a=nn.Linear(hidden.shape[1],16,bias=False)
        self.b=nn.Linear(16,width,bias=False)
        nn.init.zeros_(self.b.weight)
        self.register_buffer('gamma',gamma)
        self.register_buffer('eps',torch.tensor(eps,device=gamma.device))
        normal=self.normalise(residual)
        self.register_buffer('centre',normal.mean(0))
        self.register_buffer('scale',normal.std(0).clamp(min=.05))
        self.head=nn.Sequential(nn.Linear(width,160),nn.GELU(),nn.Linear(160,128),nn.GELU(),nn.Linear(128,72))
    def normalise(self,z):
        return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)*self.gamma
    def forward(self,inputs):
        hidden,residual=inputs
        h=residual+self.b(self.a(hidden))
        return self.head((self.normalise(h)-self.centre)/self.scale)

class FrozenPrefix:
    def __init__(self,device='cuda',net=None,tokenizer=None):
        if net is None:
            from transformers import AutoModel,AutoTokenizer
            options=dict(revision=PIN,trust_remote_code=False)
            tokenizer=AutoTokenizer.from_pretrained(MODEL,**options)
            net=AutoModel.from_pretrained(MODEL,torch_dtype=torch.bfloat16,
                attn_implementation='sdpa',use_safetensors=True,device_map={'':0},**options)
            if net.config.model_type!='qwen2' or net.config.hidden_size!=5120 or len(net.layers)!=48:
                raise RuntimeError('Unexpected Qwen model revision')
        self.net=net.requires_grad_(False).eval()
        self.device=device
        self.tok=tokenizer
        self.eps=net.config.rms_norm_eps
        self.gamma=net.norm.weight.detach().float()
    @torch.no_grad()
    def batch(self,rows):
        inputs=self.tok(strings(rows),padding=True,add_special_tokens=False,return_tensors='pt')
        return self.from_ids(inputs['input_ids'].to(self.device),inputs['attention_mask'].to(self.device))
    @torch.no_grad()
    def from_ids(self,ids,mask):
        if ids.unique(dim=0).shape[0]!=len(ids):raise ValueError('Aliased prompts')
        idx=(mask*torch.arange(mask.shape[1],device=mask.device)).max(-1).values
        at=(torch.arange(len(idx),device=mask.device),idx)
        h={}
        def pick(name):
            def save(module,args):
                h[name]=args[0][at].detach().float()
            return save
        hooks=[self.net.layers[-1].mlp.down_proj.register_forward_pre_hook(pick('hidden')),
               self.net.norm.register_forward_pre_hook(pick('residual'))]
        try:out=self.net(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[at]
        finally:
            for hook in hooks:hook.remove()
        raw=h['residual']
        expect=(raw*torch.rsqrt(raw.square().mean(-1,keepdim=True)+self.eps)).to(out.dtype)
        # The deployed readout computes the final RMSNorm in float32. Check
        # against the original lower-precision implementation before tuning.
        torch.testing.assert_close((expect*self.net.norm.weight).float(),out.float(),rtol=.02,atol=.01)
        return h['hidden'],raw
