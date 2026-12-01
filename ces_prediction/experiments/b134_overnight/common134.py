"""B134 overnight matched history-exposure learning; separate from frozen B133."""
import os,sys,json,hashlib,subprocess,time,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b134'
sys.path.insert(0,str(HERE.parent/'b133_recursive'));sys.path.insert(0,str(HERE.parent/'b133_schema'))
import adapter133
import common133 as B
import numpy as np
UNITS=B.UNITS;SCENARIOS=B.SCENARIOS;FAMILIES=('GPfast','LSTM','TCN');TRAIN_POLICIES=('observed','aware')
PINS={**B.PINS,'CES_B133_SCOPE':'B134_MATCHED_EXPOSURE_TRAIN_VAL','CES_B133_DEVICE':'frozen_replay_cpu_native_training_auto','CES_B134_SCOPE':'TRAIN_ONLY_ADAPTATION'}
save=B.save;load=B.load;sha=B.sha
ALPHAS=(0.,.25,.5,.75,1.);MAX_EPOCHS=8;PAIR_SECONDS=1200;BATCH=16;CHUNK=32
def progress(phase,**kw):
    save(OUT/'progress.json',{'phase':phase,'updated':time.time(),**kw});print('B134 '+phase+' '+json.dumps(kw,sort_keys=True),flush=True)
def sources():
    result=B.sources()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B134.md']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert blob.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n'),'Uncommitted source '+rel
        result[rel]=sha(p)
    return result
def env():assert {k:v for k,v in os.environ.items() if k.startswith('CES_')}==PINS
def choose(s,epoch=0):return SCENARIOS[(zlib.crc32((str(s['fidx'])+'|'+str(s['segment'])).encode())+epoch)%len(SCENARIOS)]
def trim(ctx,segments,scenario=None):
    out=[]
    for s in segments:
        t=ctx.G['time'][s['gi']];cap=4. if scenario is None or scenario=='free3000' else 1.+int(scenario[3:])/1000.+.31 if scenario.startswith('gap') else float('inf')
        m=t-t[0]<=cap+1e-8
        out.append({**s,'gi':s['gi'][m],'x':s['x'][m],**{k:s[k][m] for k in ('y','mask') if k in s}})
    return out
def training_split(ctx):
    R=ctx.R;files=ctx.manifest['train'];pairs={int(f):int(np.unique(R['clus'][R['fidx']==f])[0]) for f in files}
    groups=np.array(sorted(set(pairs.values())));order=np.random.default_rng(134).permutation(groups)
    n=max(1,int(np.ceil(len(groups)*.2)));cal=set(order[:n].tolist());fit=[f for f in files if pairs[f] not in cal];held=[f for f in files if pairs[f] in cal]
    assert fit and held and not set(fit)&set(held)
    return fit,held
def capture_publication_bases():
    return {rel:sha(ROOT/rel) for rel in ('PROJECT_KNOWLEDGE.md','PAPER_DESIGN.md','THESIS_RESULTS.md','HANDOVER.md','ces_prediction/check_records.py')}
