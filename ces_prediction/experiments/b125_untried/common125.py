"""Prospectively frozen untried causal loss and latent-observer comparisons."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b124_stable_observer'))
import common124 as P
B=P.B
OUT=ROOT/'data/.b125'
UNITS=P.UNITS
RULES=P.RULES
KINDS=('direct','huber','student','gaussian','observer_discrete','observer_continuous')
SEED=P.SEED
FILTER_SECONDS=P.FILTER_SECONDS
save,read,sha=P.save,P.read,P.sha
ENV={**{k:v for k,v in P.ENV.items() if not k.startswith('CES_B124_')},
     'CES_B125_SCOPE':'TRAIN_VAL_UNTRIED_MODELS','CES_B125_SEED':str(SEED),'CES_B125_OUTPUT':str(OUT)}

def sources():
    parent=read(ROOT/'docs/paper/b124_observer.json');assert parent['all_pass']
    result=P.sources();assert result==parent['sources']
    for p in [*sorted(HERE.glob('*.py')),HERE.parent/'PREREGISTRATION_B125.md',ROOT/'docs/paper/b125_plan.md']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==sha(p),'Uncommitted source: '+rel
        result[rel]=sha(p)
    p=ROOT/'docs/paper/b124_observer.json';result[p.relative_to(ROOT).as_posix()]=sha(p)
    return result

def folder(unit,kind):
    assert unit in UNITS and kind in KINDS
    return OUT/'fits'/unit/kind

def event(**extra):save(OUT/'progress.json',{'updated':time.time(),**extra})
atomic_pt=P.atomic_pt

def configure(unit,device='cuda'):
    import torch
    assert all(os.environ.get(k)==v for k,v in ENV.items()),'Explicit B125 environment required'
    assert os.environ['CES_B125_UNIT']==unit
    torch.set_num_threads(2);torch.backends.cudnn.enabled=True
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if device=='cuda':assert torch.cuda.is_available(),'No CPU fit fallback'
