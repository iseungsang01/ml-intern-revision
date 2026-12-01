"""Real TRAIN stream noninterference and GP scalar/batch qualification; no optimization."""
import common133 as C
import data133 as D
from engine133 import replay,gp_batch
import numpy as np,torch
import gpw129 as W

def main():
    C.env();sources=C.sources();ctx=D.Context();unit=C.UNITS[0];ctx.unit(unit);models=ctx.models(unit)
    candidates=ctx.prepared['train']['D10'];segments=[]
    for s in candidates:
        tm=ctx.G['time'][s['gi']]
        if len(tm)>=170 and tm[169]-tm[0]>1.2:
            segments.append({**s,'gi':s['gi'][:170],'x':s['x'][:170]})
        if len(segments)==2:break
    assert len(segments)==2,'Need two actual TRAIN streams'
    maximum=0.;cases=0
    for family in ('GPfast','LSTM','TCN','GP_to_LSTM'):
        for policy in ('observed','feedback','aware'):
            old=replay(ctx,segments,models,family,'free3000',policy)[0]
            hidden=np.concatenate([s['gi'][ctx.G['time'][s['gi']]-ctx.G['time'][s['gi'][0]]>=1.] for s in segments])
            before=ctx.G['ti'][hidden].copy();ctx.G['ti'][hidden]=before[::-1]
            try:new=replay(ctx,segments,models,family,'free3000',policy)[0]
            finally:ctx.G['ti'][hidden]=before
            assert all(np.array_equal(a,b) for a,b in zip(old,new)),'Hidden-label path leak'
            cases+=1
    for s in segments:
        gi=s['gi'];obs=gi[np.isfinite(ctx.G['ti'][gi])]
        if len(obs)<17:raise RuntimeError('Insufficient real GP history')
        for q in obs[16:24]:
            prior=obs[obs<q][-16:];h=[(i,float(ctx.G['ti'][g]),None,int(g),False) for i,g in enumerate(prior)]
            tm=np.r_[ctx.G['time'][prior],ctx.G['time'][q]]
            a=gp_batch([h],np.array([tm[-1]]),[tm])[0]
            b=W.causal_weights(tm[:-1],ctx.G['ti'][prior],tm[-1])['pred'];maximum=max(maximum,abs(a-b))
            assert np.isclose(a,b,atol=1e-6,rtol=1e-10)
    C.save(C.OUT/'qualification.json',{'all_pass':True,'sources':sources,'real_TRAIN_segments':2,
        'hidden_actual_label_permutation_invariance_cases':cases,'maximum_scalar_GP_difference_eV':maximum,'optimization_steps':0})
    C.progress('qualified',cases=cases)
if __name__=='__main__':main()
