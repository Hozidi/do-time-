"""Disposable local integration checks, no final fit or held-out queries."""
import sys,tempfile,torch,shutil
from agents import *
from training import fit
from interface import *
from gate import controls,eligible,gate
from run_trial import check_source
from transformers import Qwen2Config,Qwen2Model
def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(20011)
    toy=Qwen2Model(Qwen2Config(vocab_size=256,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128))
    ext=FrozenPrefix('cpu',toy,None)
    ids=torch.randint(0,256,(len(design()),14))
    h=ext.from_ids(ids,torch.ones_like(ids))
    r=np.random.default_rng(991)
    dummy=[r.integers(1,100,sz) for sz in [(7,72),(288,2,72),(4,7,72)]]
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        controls(root)
        for kind,inp,net in [('ward',fields(design(),'cpu'),None),('qwen',h,ext)]:
            paths=[]
            for task in ['resume','fresh']:
                folder=root/(kind+task)
                folder.mkdir()
                args=(folder,kind,48032,dummy,inp,net,lambda:None,check_source())
                if task=='resume':assert fit(*args,steps=6,cut=3) is None
                learner,empty,pred=fit(*args,steps=6)
                paths.append(pred)
            np.testing.assert_allclose(*paths,rtol=0,atol=0)
            assert pred.shape==(323,2,6,6)
            print(kind,'resume exact')
            g=gate(folder,(learner,empty,pred[:295]),lambda *args:pred[:7])
            assert not g['passed']
            try:eligible(folder)
            except RuntimeError:pass
            else:raise AssertionError('Expected rejection')
            print(kind,'failed gate blocked')
            g.pop('readout');g['passed']=True;dump(folder/'gate.json',g)
            try:eligible(folder)
            except (KeyError,RuntimeError):pass
            else:raise AssertionError('Missing readout')
    print('Local integration passed')
if __name__=='__main__':smoke()
