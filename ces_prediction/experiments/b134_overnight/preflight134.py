"""Actual TRAIN input/step matching and small paired optimizer smoke before overnight wait."""
import common134 as C
import train134 as T
import data133 as D
import engine133 as E
from run134 import replay_function
import numpy as np,torch,copy
from sklearn.ensemble import HistGradientBoostingRegressor
from audit131 import tree_prediction

def main():
    C.env();assert not (C.OUT/'preflight.json').exists();sources=C.sources();ctx=D.Context();unit=C.UNITS[0];ctx.unit(unit);models=ctx.models(unit)
    chosen=[]
    for s in ctx.prepared['train']['D10']:
        if len(s['gi'])<170:continue
        ss={**s,'gi':s['gi'][:170],'x':s['x'][:170]};tm=ctx.G['time'][ss['gi']];row=ctx.lookup[ss['gi']];safe=np.maximum(row,0)
        m=(row>=0)&ctx.ctx.S['common_F'][safe]&(tm-tm[0]>=1.-1e-8)&np.isfinite(ctx.R['tg_F'][safe])
        if m.sum()>=10:chosen.append(ss)
        if len(chosen)==2:break
    assert len(chosen)==2,'Need two eligible real TRAIN streams'
    dev,device=T.device();qualified={};matches={}
    C.B.progress=C.progress;replay,derivation=replay_function()
    for family in ('LSTM','TCN'):
        qualified[family]=T.qualify(ctx,models[family],chosen,dev)
        for policy in C.TRAIN_POLICIES:
            expected=E.replay(ctx,chosen,models,family,'free3000',policy)[0]
            x,y,mask,tm,ti,keep,lengths=T.batch_arrays(ctx,chosen,['free3000']*2)
            model=copy.deepcopy(models[family]).cpu().eval();last=np.full(2,-1,int);prev=None;state=None;actual=[[] for _ in chosen]
            with torch.inference_mode():
                for j in range(x.shape[1]):
                    row=T.inputs_for_step(x,tm,ti,keep,lengths,j,last,prev,policy,ctx.stats)
                    out,state=model.forward_step(torch.from_numpy(row),state)
                    if out.ndim==2:out=out[:,0]
                    prev=out.numpy().astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu']
                    for i in range(2):actual[i].append(prev[i])
            difference=max(float(np.max(abs(np.array(a)-b))) for a,b in zip(actual,expected))
            assert all(np.allclose(a,b,atol=.1,rtol=1e-4) for a,b in zip(actual,expected)),'Training/evaluation input policy mismatch'
            matches[family+'|'+policy]=difference
    # Small real-data native paired fits, explicitly separate from all production checkpoints.
    original_out=C.OUT;epochs=C.MAX_EPOCHS;C.OUT=original_out/'smoke';C.MAX_EPOCHS=1
    try:
        for family in ('LSTM','TCN'):T.pair(ctx,unit,family,models[family],chosen,dev)
    finally:C.OUT=original_out;C.MAX_EPOCHS=epochs
    f8,mb,me=ctx.ctx.unit_arrays({'fit':ctx.manifest['train']});xs,gp=ctx.ctx.matrices('D10',f8,mb,me)
    rows=np.flatnonzero(np.isin(ctx.R['fidx'],ctx.manifest['train'])&ctx.ctx.S['common_F'])[:128]
    assert len(rows)==128;x=xs['TX'][rows];y=ctx.R['tg_F'][rows]-gp[rows]
    tree=HistGradientBoostingRegressor(early_stopping=False,max_iter=2,random_state=20261116).fit(x,y)
    assert np.allclose(tree.predict(x),tree_prediction(tree,x),atol=1e-8)
    assert C.sources()==sources
    C.save(C.OUT/'preflight.json',{'all_pass':True,'sources':sources,'device':device,'qualification':qualified,'policy_replay_maximum_eV':matches,
        'native_paired_smoke_epochs':1,'native_smoke_fits':4,'GP_smoke_trees':2,'GP_real_TRAIN_rows':len(rows),'production_fits':0,'derivation':derivation})
    C.progress('preflight_passed',production_fits=0)
if __name__=='__main__':main()
