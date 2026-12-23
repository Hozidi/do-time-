"""Modal entrypoint. Only the explicit study files travel to either job."""
from pathlib import Path
import modal
APP='clock-last-840371'
VOLUME='clock-final-840371'
app=modal.App(APP)
results=modal.Volume.from_name(VOLUME,create_if_missing=True)
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('torch==2.6.0','numpy==1.26.4','transformers==4.51.3',
                    'safetensors==0.5.3','tokenizers==0.21.1','huggingface_hub==0.30.2','accelerate==1.6.0')
       .env({'HF_HOME':'/tmp/final_qwen','HF_HUB_DISABLE_TELEMETRY':'1',
             'HF_HUB_DOWNLOAD_TIMEOUT':'100','TOKENIZERS_PARALLELISM':'false',
             'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1'}))
if modal.is_local():
    root=Path(__file__).resolve().parent
    for filename in ['PLAN.md','PLAN.sha256','SOURCE.sha256','agents.py','training.py','run_trial.py',
            'interface.py','gate.py','transfer.py','simulator.py','independent.py','decoder.py','policy.py']:
        image=image.add_local_file(root/filename,'/experiment/'+filename)

def execute_job(name):
    import sys,json,torch,traceback
    sys.path.insert(0,'/experiment')
    results.reload()
    from run_trial import execute
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('No GPU')
    print(name,torch.cuda.get_device_name(),flush=True)
    base=Path('/results')
    try:
        return execute(base,name,results.commit)
    except Exception:
        (base/name).mkdir(exist_ok=True)
        (base/name/'error.txt').write_text(traceback.format_exc()[-6000:])
        results.commit()
        raise
KW=dict(image=image,retries=0,max_containers=1,scaledown_window=2,volumes={'/results':results})
@app.function(gpu='L4',cpu=2.0,memory=16384,timeout=900,**KW)
def train_ward():
    return execute_job('ward')
@app.function(gpu='L40S',cpu=4.0,memory=32768,timeout=1800,**KW)
def train_qwen():
    return execute_job('qwen')
@app.local_entrypoint()
def main(which:str):
    import json
    if which not in ('both','ward','qwen'):raise ValueError('Select both, ward or qwen')
    pending=[]
    for name,job in [('ward',train_ward),('qwen',train_qwen)]:
        if which in ('both',name):
            call=job.spawn()
            print('Started',name,call.object_id,flush=True)
            pending.append((name,call))
    errors=[]
    for name,call in pending:
        try:print('RESULT',name,json.dumps(call.get()),flush=True)
        except Exception as exc:
            print('Failed',name,str(exc)[:1200],flush=True);errors.append(name)
    if errors:raise RuntimeError('Unfinished jobs '+str(errors))
