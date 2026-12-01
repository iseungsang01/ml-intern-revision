"""Qualification then complete frozen VAL sequential replays. No model updates."""
import common133 as C
import data133 as D
from engine133 import replay
import numpy as np,torch

def qualify(ctx,unit,family,z):
    row=z['row'];mask=(row>=0);r=row[mask];prediction=z['prediction'][mask]
    stored=None;key=None
    if family in ('hold','GP'):
        path=C.ROOT/'data/.b105/trees'/unit/'D10__F__val.npz';stored=dict(np.load(path));key='est'
        I=C.P.SF.K.load_inputs('D10');stored[key]=I['H' if family=='hold' else 'G'][stored['idx']]
    elif family in ('GPfast','shared'):
        suffix='' if family=='GPfast' else '__mixture'
        path=C.ROOT/'data/.b105/trees'/unit/('D10__F__val'+suffix+'.npz');stored=dict(np.load(path));key='est'
    elif family in ('C','D'):
        path=C.ROOT/'data/.b132'/unit/'D10_VAL.npz';stored=dict(np.load(path));stored['est']=stored['prediction'][:,5 if family=='C' else 6];key='est'
    elif family=='TCN':
        path=C.ROOT/'data/.b105/predictions'/f'{unit}__TCN35__val__D10.npz';stored=dict(np.load(path));stored['est']=stored['est'][:,0];key='est'
    else:
        folder={'LSTM':'data/.b116','LSTM_focused':'data/.b117_focused','LSTM_anchor':'data/.b119'}[family]
        path=C.ROOT/folder/'val'/f'{unit}_D10.npz';stored=dict(np.load(path))
        key='Seq_lstm_s1701' if family=='LSTM' else 'prediction'
        private=C.load(C.ROOT/'data/colab_b111/private_map.json');stored['idx']=np.array(private['row_inverse'])[stored['idx']]
    # Complete original common support, including prefix rows, must qualify before stress readout.
    order=np.argsort(r);pos=np.searchsorted(r[order],stored['idx']);assert (pos<len(r)).all()
    assert np.array_equal(r[order[pos]],stored['idx'])
    a=prediction[order[pos]];b=stored[key];difference=float(np.max(np.abs(a-b)))
    tol=1e-6 if family in ('hold','GP','GPfast','shared','C','D') else .1
    assert np.allclose(a,b,atol=tol,rtol=1e-4 if tol>.001 else 1e-10),'Normal replay mismatch '+family+' '+str(difference)
    return {'rows':len(a),'maximum_difference_eV':difference,'atol_eV':tol,'reference':path.relative_to(C.ROOT).as_posix(),'reference_sha256':C.sha(path)}

def collect(ctx,segments,preds,ages,counts,scenario):
    gi=np.concatenate([s['gi'] for s in segments]);row=ctx.lookup[gi]
    phase=[]
    for s in segments:
        tm=ctx.G['time'][s['gi']];p=C.phase(tm,scenario)
        if scenario.startswith('gap'):
            # Align return bins to the first query which can consume an actually restored source.
            e=tm-tm[0];gap=int(scenario[3:])/1000.;keep=C.available(tm,ctx.frame[s['gi']],scenario)
            valid=keep&np.isfinite(ctx.G['ti'][s['gi']])
            p[p>=5]=-1
            for cut in np.arange(1.,float(e[-1])+1e-8,2.):
                src=np.flatnonzero(valid&(e>=cut+gap-1e-8)&(e<cut+2.-1e-8))
                if not len(src) or src[0]+1>=len(tm):continue
                first=src[0]+1;delta=tm-tm[first]
                good=(np.arange(len(tm))>=first)&(e<cut+2.-1e-8)
                p[good&(delta<=.05+1e-8)]=5
                p[good&(delta>.05+1e-8)&(delta<=.1+1e-8)]=6
                p[good&(delta>.1+1e-8)&(delta<=.3+1e-8)]=7
        phase.append(p)
    return dict(gi=gi,row=row,prediction=np.concatenate(preds),age=np.concatenate(ages),pseudo_count=np.concatenate(counts),phase=np.concatenate(phase))

def main():
    C.env();sources=C.sources();assert not (C.OUT/'started.json').exists(),'No blind replay restart'
    C.save(C.OUT/'started.json',{'started':C.time.time(),'sources':sources,'env':C.PINS,'optimization_steps':0})
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.use_deterministic_algorithms(True)
    ctx=D.Context();files=[];qualifications={};normal={}
    for unit in C.UNITS:
        segments=ctx.unit(unit);models=ctx.models(unit);families=list(C.FAMILIES)
        if unit==C.UNITS[0]:families+=['LSTM_focused','LSTM_anchor']
        for scenario in C.SCENARIOS:
            policies=('observed',) if scenario=='normal' else C.POLICIES if scenario.startswith('gap') else ('observed','feedback','aware')
            for policy in policies:
                names=families+(list(C.HYBRIDS) if policy=='aware' else [])
                for family in names:
                    folder=C.OUT/unit;folder.mkdir(exist_ok=True);path=folder/f'{scenario}__{policy}__{family}.npz'
                    parts=[];traces=[];runtime=0.
                    for start in range(0,len(segments),32):
                        batch=segments[start:start+32]
                        if scenario=='free3000' or scenario.startswith('gap'):
                            cap=4. if scenario=='free3000' else 1.+int(scenario[3:])/1000.+.31
                            batch=[{**s,'gi':s['gi'][(ctx.G['time'][s['gi']]-ctx.G['time'][s['gi'][0]])<=cap+1e-8],
                                'x':s['x'][(ctx.G['time'][s['gi']]-ctx.G['time'][s['gi'][0]])<=cap+1e-8]} for s in batch]
                        p,a,c,receipt=replay(ctx,batch,models,family,scenario,policy,trace=(start==0))
                        parts.append(collect(ctx,batch,p,a,c,scenario));runtime+=receipt['compute_batch_seconds'];traces.extend(receipt['trace'])
                    z={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};assert np.isfinite(z['prediction']).all(),'Numerical failure, no silent clipping/exclusion'
                    if scenario=='normal' and policy=='observed':qualifications[unit+'|'+family]=qualify(ctx,unit,family,z)
                    np.savez_compressed(path,**z)
                    tracepath=path.with_suffix('.trace.json');C.save(tracepath,traces)
                    files.append({'unit':unit,'scenario':scenario,'policy':policy,'family':family,'path':path.relative_to(C.ROOT).as_posix(),
                        'sha256':C.sha(path),'trace':tracepath.relative_to(C.ROOT).as_posix(),'trace_sha256':C.sha(tracepath),
                        'grid_rows':len(z['gi']),'batched_compute_seconds':runtime})
                    C.save(C.OUT/'files_partial.json',files);C.progress('completed_replay',unit=unit,scenario=scenario,policy=policy,family=family,completed=len(files))
        del models
    assert C.sources()==sources
    C.save(C.OUT/'replay_complete.json',{'sources':sources,'inputs':ctx.receipts,'qualifications':qualifications,'files':files,'optimization_steps':0,'all_pass':True})
    C.progress('replays_complete',files=len(files))
if __name__=='__main__':main()
