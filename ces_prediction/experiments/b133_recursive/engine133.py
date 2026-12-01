"""Full prefix replay: own output, never hidden truth, advances recursive buffers."""
import common133 as C
import data133 as D
import numpy as np,torch,time
from gp131 import solve_batch

def gp_batch(histories,queries,times):
    result=np.full(len(histories),np.nan)
    for count in set(min(16,len(h)) for h in histories):
        if count==0:continue
        ids=[i for i,h in enumerate(histories) if min(16,len(h))==count]
        ts=np.array([[times[i][a[0]] for a in histories[i][-16:][::-1]] for i in ids])
        vs=np.array([[a[1] for a in histories[i][-16:][::-1]] for i in ids]);q=queries[ids]
        result[ids]=vs.mean(1);active=(vs.std(1)>0)&(count>=2)
        if active.any():
            p,_,_=solve_batch(ts[active],vs[active],q[active],'cpu');result[np.array(ids)[active]]=p
    return result

def replay(ctx,segments,models,family,scenario,policy,trace=False):
    """Batch across independent original segments; padding never becomes an observation."""
    n=len(segments);lengths=np.array([len(s['gi']) for s in segments]);times=[ctx.G['time'][s['gi']] for s in segments]
    masks=[C.available(t,ctx.frame[s['gi']],scenario) for s,t in zip(segments,times)]
    buffers=[[] for _ in segments];reals=[[] for _ in segments];prev=np.full(n,np.nan)
    outputs=[np.full(k,np.nan) for k in lengths];ages=[np.full(k,np.nan) for k in lengths]
    counts=[np.zeros(k,dtype=np.int8) for k in lengths];state=None;examples=[];elapsed=0.
    hybrid=family in C.HYBRIDS;isnn=family.startswith('LSTM') or family=='TCN' or hybrid
    neural=models['LSTM' if hybrid else family] if isnn else None
    with torch.inference_mode():
        for j in range(int(lengths.max())):
            if j%200==0:C.progress('replay',family=family,scenario=scenario,policy=policy,step=j,max_steps=int(lengths.max()),segments=n)
            alive=np.flatnonzero(j<lengths)
            for i in alive:
                s=segments[i]
                if j:
                    k=j-1;g=s['gi'][k];value=ctx.G['ti'][g]
                    if masks[i][k] and np.isfinite(value):
                        item=(k,float(value),s['x'][k,:13].copy(),int(g),False)
                        reals[i].append(item);reals[i]=reals[i][-16:]
                        if policy in ('purge','aware'):buffers[i]=reals[i].copy()
                        else:buffers[i].append(item)
                    elif policy!='observed' and reals[i] and np.isfinite(prev[i]):
                        buffers[i].append((k,float(prev[i]),s['x'][k,:13].copy(),int(g),True))
                    buffers[i]=buffers[i][-16:]
            started=time.perf_counter();pred=np.full(n,ctx.stats['ti_mu'])
            if isnn:
                x=np.zeros((n,35),dtype=np.float32)
                for i in alive:x[i]=D.nn_row(segments[i]['x'][j],buffers[i],reals[i],j,times[i],policy,ctx.stats)
                out,state=neural.forward_step(torch.from_numpy(x),state);z=out.numpy()
                if z.ndim==2:z=z[:,0]
                pred=z.astype('float64')*ctx.stats['ti_sd']+ctx.stats['ti_mu']
            gp=None;xsave=None
            if not isnn or hybrid:
                hs=[buffers[i] for i in alive];tt=[times[i] for i in alive]
                gp=gp_batch(hs,np.array([times[i][j] for i in alive]),tt)
                has=np.array([bool(h) for h in hs]);ids=alive[has]
                if len(ids):
                    values=[D.tree_row(ctx,int(segments[i]['gi'][j]),buffers[i],reals[i],policy,gp[p],times[i],j) for p,i in enumerate(alive) if has[p]]
                    xs=np.array([v[0] for v in values]);age=np.array([v[1] for v in values]);xsave=xs
                    model=models.get('GPfast' if hybrid else family)
                    correction=model.predict(xs) if model is not None else np.zeros(len(xs))
                    if family=='D':correction*=C.S.scales(ctx.profile,age)
                    estimate=gp[has]+correction
                    if family=='hold':estimate=np.array([buffers[i][-1][1] for i in ids])
                    if hybrid:
                        realage=np.array([(times[i][j]-times[i][reals[i][-1][0]]) for i in ids])
                        if family=='blend_half':w=np.full(len(ids),.5)
                        else:
                            w=np.clip((realage-.1)/.4,0,1)
                            if family=='LSTM_to_GP':w=1-w
                        pred[ids]=(1-w)*estimate+w*pred[ids]
                    else:pred[ids]=estimate
            elapsed+=time.perf_counter()-started
            for i in alive:
                outputs[i][j]=pred[i]
                if reals[i]:ages[i][j]=(times[i][j]-times[i][reals[i][-1][0]])*1000.
                counts[i][j]=sum(a[4] for a in buffers[i])
            if trace and j%97==0:
                for i in alive[:2]:
                    examples.append({'step':j,'segment':int(i),'gi':int(segments[i]['gi'][j]),'prediction':float(pred[i]),
                        'history_gi':[a[3] for a in buffers[i]],'history_value':[a[1] for a in buffers[i]],
                        'pseudo':[bool(a[4]) for a in buffers[i]],'real_age_ms':None if not reals[i] else float(ages[i][j])})
            prev=pred
    return outputs,ages,counts,{'compute_batch_seconds':elapsed,'rows':int(lengths.sum()),'trace':examples}
