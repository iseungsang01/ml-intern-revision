"""Bounded, registered conditional-trajectory neural PINN pilot; no TEST access."""
import hashlib
import json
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
OUT=ROOT/'data/.b122'
UNITS=B.UNITS
RULES=B.TRAIN_RULES
KINDS=('control','positive','relaxation','rate','heating','combined')
SEED=1701
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)
save,read,sha=B.save,B.load,B.sha
ENV={**{k:v for k,v in B.env(UNITS[0]).items() if not k.startswith('CES_B105_')},
     'CES_SEQ_EPOCHS':'500','CES_B122_SCOPE':'TRAIN_VAL_NEURAL_PINN','CES_B122_SEED':str(SEED),
     'CES_B122_OUTPUT':str(OUT),'CUBLAS_WORKSPACE_CONFIG':':4096:8'}


def sources():
    result=B.guard()
    for p in [*sorted(HERE.glob('*.py')),HERE.parent/'PREREGISTRATION_B122.md']:
        rel=p.relative_to(ROOT).as_posix()
        blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT,creationflags=FLAGS)
        assert hashlib.sha256(blob).hexdigest()==sha(p),'Uncommitted source: '+rel
        result[rel]=sha(p)
    diagnostic=ROOT/'docs/paper/b121_feasibility.json'
    z=read(diagnostic)
    assert z['independent_audit']['all_pass']
    result[diagnostic.relative_to(ROOT).as_posix()]=sha(diagnostic)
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
    assert all(os.environ.get(k)==v for k,v in ENV.items()),'Explicit B122 env required'
    assert os.environ.get('CES_B122_UNIT')==unit
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if device=='cuda':assert torch.cuda.is_available(),'No CPU fit fallback'

