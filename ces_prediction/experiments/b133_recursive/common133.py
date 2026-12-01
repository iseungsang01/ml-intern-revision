"""Registered B133 frozen-model recursive operation, no fits or TEST access."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,hashlib,subprocess,time
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b133'
for folder in ('b131_residual_gate','b132_scenario_scale','b116_temporal','b117_lstm_focus','b119_anchor_lstm','b105_merit'):
    sys.path.insert(0,str(HERE.parent/folder))
import common131 as P
import common132 as S
UNITS=P.UNITS
SCENARIOS=('normal','K10','gap100','gap500','gap1000','free3000')
POLICIES=('observed','feedback','purge','aware')
FAMILIES=('hold','GP','GPfast','shared','C','D','LSTM','TCN')
HYBRIDS=('GP_to_LSTM','LSTM_to_GP','blend_half')
PINS={'CES_DROP_STUCK_TARGETS':'1','CES_TI_SPIKE_CUT_EV':'3000','CES_PER_SHOT_NORM':'0',
      'CES_B133_SCOPE':'FROZEN_VAL_RECURSIVE','CES_B133_DEVICE':'cpu','CES_SEQ_ZERO_MC':'1','CES_SEQ_ZERO_VT_HISTORY':'1'}
save=P.save;load=P.load;sha=P.sha
def progress(phase,**kw):
    save(OUT/'progress.json',{'phase':phase,'updated':time.time(),**kw})
    print('B133 '+phase+' '+json.dumps(kw,sort_keys=True),flush=True)
def sources():
    paths=[*HERE.rglob('*.py'),HERE.parent/'PREREGISTRATION_B133.md']
    for folder in ('b131_residual_gate','b132_scenario_scale','b116_temporal','b119_anchor_lstm','b105_merit','b75_availability','b73_targets','b129_gp_anatomy','b90_methods'):
        paths.extend((HERE.parent/folder).glob('*.py'))
    result={}
    for p in paths:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes()
        committed=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==committed.replace(b'\r\n',b'\n'),'Uncommitted source '+rel
        result[rel]=sha(p)
    return result
def env():
    actual={k:v for k,v in os.environ.items() if k.startswith('CES_')}
    assert actual==PINS,(actual,PINS)
def available(times,frame,scenario):
    e=np.asarray(times)-times[0]
    if scenario=='normal':return np.ones(len(e),bool)
    if scenario=='K10':return (frame>=0)&(frame%10==0)
    if scenario=='free3000':return e<1.-1e-8
    gap=int(scenario[3:])/1000.
    return (e<1.-1e-8)|(((e-1.)%2.)>=gap-1e-8)
def phase(times,scenario):
    e=np.asarray(times)-times[0];labels=np.full(len(e),-1,dtype=np.int8)
    if scenario in ('normal','K10'):labels[e>=1.-1e-8]=0;return labels
    if scenario=='free3000':
        a=e-1.;labels[(a>=-1e-8)&(a<=.1+1e-8)]=1
        labels[(a>.1+1e-8)&(a<=.5+1e-8)]=2
        labels[(a>.5+1e-8)&(a<=1.+1e-8)]=3
        labels[(a>1.+1e-8)&(a<=3.+1e-8)]=4
        return labels
    gap=int(scenario[3:])/1000.;q=(e-1.)%2.;warm=e>=1.-1e-8
    labels[warm&(q<gap-1e-8)]=1
    # At least one grid-step delay: first restored source is consumed at the following query.
    r=q-gap;labels[warm&(r>=-1e-8)&(r<=.05+1e-8)]=5
    labels[warm&(r>.05+1e-8)&(r<=.1+1e-8)]=6
    labels[warm&(r>.1+1e-8)&(r<=.3+1e-8)]=7
    return labels
PHASES={0:'steady',1:'blackout_or_0_100ms',2:'100_500ms',3:'500_1000ms',4:'1000_3000ms',5:'return_0_50ms',6:'return_50_100ms',7:'return_100_300ms'}
def checkpoint(path,expected,receipts):
    assert path.is_file() and sha(path)==expected,'Checkpoint provenance mismatch '+str(path)
    receipts[path.relative_to(ROOT).as_posix()]=expected
    return path
