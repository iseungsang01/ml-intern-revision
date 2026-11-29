"""Registered causal neural ablation with literature-informed NBI memory."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

_popen=subprocess.Popen
class HiddenPopen(_popen):
    def __init__(self,*args,**kw):
        kw['creationflags']=kw.get('creationflags',0)|getattr(subprocess,'CREATE_NO_WINDOW',0)
        super().__init__(*args,**kw)
subprocess.Popen=HiddenPopen
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b105_merit'))
import common105 as B
OUT=ROOT/'data/.b123'
UNITS=B.UNITS
RULES=B.TRAIN_RULES
KINDS=('raw_soft','filtered_soft','raw_hard','filtered_hard')
SEED=1701
FILTER_SECONDS=(.02,.05,.1)
save,read,sha=B.save,B.load,B.sha
ENV={**{k:v for k,v in B.env(UNITS[0]).items() if not k.startswith('CES_B105_')},
     'CES_SEQ_EPOCHS':'1000','CES_B123_SCOPE':'TRAIN_VAL_CAUSAL_PHYSICS',
     'CES_B123_SEED':str(SEED),'CES_B123_OUTPUT':str(OUT),
     'CUBLAS_WORKSPACE_CONFIG':':4096:8'}

def sources():
    result=B.guard()
    files=[*sorted(HERE.glob('*.py')),HERE.parent/'PREREGISTRATION_B123.md',
           ROOT/'docs/paper/pinn_literature_design_20261129.md']
    for p in files:
        rel=p.relative_to(ROOT).as_posix()
        blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==sha(p),'Uncommitted source: '+rel
        result[rel]=sha(p)
    for name in ('b122_pinn.json','b121_feasibility.json'):
        p=ROOT/'docs/paper'/name;assert read(p)['all_pass'] if name=='b122_pinn.json' else read(p)['independent_audit']['all_pass']
        result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result

def folder(unit,kind):
    assert unit in UNITS and kind in KINDS
    return OUT/'fits'/unit/kind

def event(**extra):save(OUT/'progress.json',{'updated':time.time(),**extra})

def atomic_pt(path,value):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)

def configure(unit,device='cuda'):
    import torch
    assert all(os.environ.get(k)==v for k,v in ENV.items()),'Explicit B123 env required'
    assert os.environ['CES_B123_UNIT']==unit
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if device=='cuda':assert torch.cuda.is_available(),'No CPU fit fallback'
