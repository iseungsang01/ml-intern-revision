"""B132 fixed scenario-balanced residual training and evaluation definitions."""
import sys,json,hashlib,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OUT=ROOT/'data/.b132';REG=HERE.parent/'PREREGISTRATION_B132.md'
sys.path.insert(0,str(HERE.parent/'b131_residual_gate'))
import common131 as P
import numpy as np
sys.path.insert(0,str(HERE.parent/'b78_sparse'))
import common78 as K78
UNITS=P.UNITS;TRAIN_RULES=P.RULES;RULES=TRAIN_RULES+('K10',)
ARMS=('specialized100','mixture100','mixture700','weighted100','normalized100','weighted700','normalized700','GP')
PAIRS=(('normalized100','mixture100'),('normalized700','mixture700'),('weighted100','mixture100'),
       ('weighted700','mixture700'),('normalized100','weighted100'),('normalized700','weighted700'),
       ('normalized100','specialized100'),('normalized700','specialized100'),('mixture700','mixture100'),
       ('specialized100','mixture100'),('normalized700','normalized100'))
EDGES=np.array([15.,55.,105.,305.,655.,1005.]);SEED=132
PINS={'CES_B132_SCOPE':'TRAIN_SCALE_F_SCENARIO_VAL','CES_DROP_STUCK_TARGETS':'1',
      'CES_TI_SPIKE_CUT_EV':'3000','CES_PER_SHOT_NORM':'0','CES_B132_DEVICE':'cpu_matched_HGB'}
save=P.save;load=P.load;sha=P.sha
def sources():
    result=P.sources()
    for p in [*sorted(HERE.glob('*.py')),REG,HERE.parent/'b78_sparse/common78.py']:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n'),'Uncommitted source: '+rel
        result[rel]=sha(p)
    return result
def env():
    import os
    assert {k:v for k,v in os.environ.items() if k.startswith('CES_')}==PINS
    return dict(PINS)
def progress(phase,**v):
    OUT.mkdir(exist_ok=True);save(OUT/'progress.json',{'updated':time.time(),'phase':phase,**v})
    print('B132 '+phase+' '+json.dumps(v,sort_keys=True),flush=True)
def matrices(ctx,rule,f8,mb,me):
    if rule!='K10':
        xs,gp=ctx.matrices(rule,f8,mb,me);I=P.SF.K.load_inputs(rule)
        return xs,gp,ctx.S['S_F' if rule=='S' else 'common_F'],I
    I=K78.load_inputs('K10');H=P.SF.K.history_matrix(ctx.R['tstep'],I)
    A=P.SF.K.anchor_scalars(ctx.R['gi'],I['anc_g'],mb,me,ctx.mr_b,ctx.mr_e)
    xs=P.SF.Lazy(H,f8,A);mask=K78.load_npz(K78.CACHE/'sets.npz')['common_F']
    return xs,I['G'],mask,I
def profile(parts):
    # Each training rule contributes mass1/7; labels here are causal-GP errors, not in-sample boosted-tree errors.
    age=np.concatenate([p['age'] for p in parts]);error=np.concatenate([p['y'] for p in parts])
    weights=np.concatenate([np.full(len(p['y']),1/(7*len(p['y']))) for p in parts])
    group=np.searchsorted(EDGES,age,side='left');risk=float(np.sum(weights*error**2));assert risk>1e-20
    mass=np.bincount(group,weights=weights,minlength=7);ss=np.bincount(group,weights=weights*error**2,minlength=7)
    ratio=np.clip((ss+.01*risk)/(mass+.01)/risk,.01,100.)
    return {'global_GP_MSE_eV2':risk,'bin_weight':mass.tolist(),'bin_rows':np.bincount(group,minlength=7).tolist(),
            'bin_GP_squared_error_sum':ss.tolist(),'scale':np.sqrt(ratio).tolist(),'regularization':.01,'floor_ratio':.01,'cap_ratio':100.}
def scales(p,age):return np.array(p['scale'])[np.searchsorted(EDGES,age,side='left')]
def qualify_k10(R,G,I,rows):
    import gpw129 as W
    frame,_=K78.frame_index(G);sample=rows[np.linspace(0,len(rows)-1,min(128,len(rows)),dtype='int64')];maximum=0.
    for row in sample:
        q=int(R['gi'][row]);eligible=np.flatnonzero(np.isfinite(G['ti'])&(G['fidx']==G['fidx'][q])&(G['seg']==G['seg'][q])&(G['time']<G['time'][q])&(frame>=0)&(frame%10==0))
        keep=eligible[::-1][:16];assert len(keep)>0 and (keep<q).all()
        pred=W.causal_weights(G['time'][keep],G['ti'][keep],G['time'][q])['pred']
        maximum=max(maximum,abs(pred-I['G'][row]));assert np.isclose(pred,I['G'][row],atol=1e-6,rtol=1e-10)
    return {'real_TRAIN_rows':len(sample),'max_GP_difference_eV':maximum}
def scope_definitions(records):
    scopes={'all7':([i for i,r in enumerate(records) if r['rule']!='K10'],False),
      'all8':(list(range(len(records))),False),'K10':([i for i,r in enumerate(records) if r['rule']=='K10'],False),
      'D10':([i for i,r in enumerate(records) if r['rule']=='D10'],False),'matched8':(list(range(len(records))),True)}
    for unit in UNITS:
        ids=[i for i,r in enumerate(records) if r['unit']==unit]
        scopes[unit+'_7']=([i for i in ids if records[i]['rule']!='K10'],False)
        scopes[unit+'_8']=(ids,False);scopes[unit+'_matched8']=(ids,True)
    scopes.update({r['unit']+'|'+r['rule']:([i],False) for i,r in enumerate(records)})
    return scopes
