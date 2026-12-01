"""Independent buffer reconstruction, functional neural equations and all bootstrap intervals."""
import common133 as C
import data133 as D
import numpy as np,torch
from torch.nn import functional as F
from audit131 import tree_prediction
import gpw129 as W

def neural_forward(model,x,anchor=False,tcn=False):
    p={k:v.detach().cpu() for k,v in model.state_dict().items()};x=torch.tensor(x[None],dtype=torch.float32)
    def lin(x,name):return F.linear(x,p[name+'.weight'],p[name+'.bias'])
    def norm(x,name,width):return F.layer_norm(x,(width,),p[name+'.weight'],p[name+'.bias'],1e-5)
    with torch.inference_mode():
        if tcn:
            h=F.gelu(lin(x,'stem'))
            for k,d in enumerate((1,2,4,8,16,32)):
                name='blocks.'+str(k);z=F.gelu(norm(h,name+'.norm',128)).transpose(1,2)
                z=F.conv1d(F.pad(z,(2*d,0)),p[name+'.conv.weight'],p[name+'.conv.bias'],dilation=d).transpose(1,2)
                h=h+F.gelu(z)
            h=norm(h,'heads.norm',128);out=lin(F.gelu(lin(h,'heads.head_F.0')),'heads.head_F.2')[0,:,0]
        else:
            h=torch.zeros(1,64);cell=h.clone();out=[]
            for v in x[0]:
                z=F.linear(v[None],p['recurrent.weight_ih_l0'],p['recurrent.bias_ih_l0'])
                z=z+F.linear(h,p['recurrent.weight_hh_l0'],p['recurrent.bias_hh_l0']);i,f,g,o=z.chunk(4,-1)
                cell=torch.sigmoid(f)*cell+torch.sigmoid(i)*torch.tanh(g);h=torch.sigmoid(o)*torch.tanh(cell)
                value=lin(F.gelu(lin(norm(h,'readout.0',64),'readout.1')),'readout.3')[0,0]
                if anchor and v[18]>.5:value=value+v[16]
                out.append(value)
            out=torch.stack(out)
    return out.numpy().astype('float64')

def verify_file(ctx,segments,models,rec):
    z=dict(np.load(C.ROOT/rec['path']));assert C.sha(C.ROOT/rec['path'])==rec['sha256'];assert np.isfinite(z['prediction']).all()
    assert C.sha(C.ROOT/rec['trace'])==rec['trace_sha256']
    family,scenario,policy=rec['family'],rec['scenario'],rec['policy'];offset=0;numeric=0;maximum=0.;checked=0
    hybrid=family in C.HYBRIDS
    for s in segments:
        gi=s['gi'];tm=ctx.G['time'][gi]
        if scenario=='free3000' or scenario.startswith('gap'):
            cap=4. if scenario=='free3000' else 1.+int(scenario[3:])/1000.+.31
            gi=gi[tm-tm[0]<=cap+1e-8];tm=ctx.G['time'][gi]
        n=len(gi);pred=z['prediction'][offset:offset+n]
        assert np.array_equal(z['gi'][offset:offset+n],gi)
        e=tm-tm[0]
        if scenario=='normal':keep=np.ones(n,bool)
        elif scenario=='K10':keep=(ctx.frame[gi]>=0)&(ctx.frame[gi]%10==0)
        elif scenario=='free3000':keep=e<1.-1e-8
        else:keep=(e<1.-1e-8)|(((e-1.)%2.)>=int(scenario[3:])/1000.-1e-8)
        buffer=[];real=[];xx=[];gp_preds={};gated=[]
        do_numeric=checked<2 and n>=150
        for j,g in enumerate(gi):
            if j:
                u=j-1;value=ctx.G['ti'][gi[u]]
                if keep[u] and np.isfinite(value):
                    item=(u,float(value),False);real=(real+[item])[-16:]
                    buffer=real.copy() if policy in ('purge','aware') else buffer+[item]
                elif policy!='observed' and real:buffer.append((u,float(pred[u]),True))
                buffer=buffer[-16:]
            assert all(gi[k]<g for k,_,_ in buffer)
            assert sum(item[2] for item in buffer)==int(z['pseudo_count'][offset+j])
            if real:
                age=(tm[j]-tm[real[-1][0]])*1000.
                assert np.isclose(age,z['age'][offset+j],atol=1e-9)
            if do_numeric:
                x=np.zeros(35,np.float32);x[:13]=(ctx.G['fast'][g].astype(np.float32)-ctx.stats['fast_mu'])/ctx.stats['fast_sd']
                x[15]=np.float32(np.log1p(tm[j]-tm[j-1])) if j else 0.
                if buffer:
                    a=real[-1] if policy=='aware' else buffer[-1];last=buffer[-1]
                    x[16]=(last[1]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];x[17]=np.log1p(tm[j]-tm[a[0]]);x[18]=1
                    x[22:]=(ctx.G['fast'][gi[a[0]]].astype(np.float32)-ctx.stats['fast_mu'])/ctx.stats['fast_sd']
                xx.append(x)
                if buffer and (j%97==0 or hybrid):
                    # Independent scalar GP and numeric tree traversal on sampled rows; all steps for hybrids.
                    hs=buffer[-16:];gp=W.causal_weights([tm[k] for k,_,_ in hs],[v for _,v,_ in hs],tm[j])['pred']
                    a=real[-1] if policy=='aware' else buffer[-1];h=buffer[-1][1];v=np.array([q[1] for q in buffer[-10:]])
                    th=[np.nan]*5 if len(v)<3 else [v.mean(),v.std(),v[-1]-v.mean(),v[-1]-v[-2],len(v)]
                    r=ctx.lookup[g];dt=ctx.R['tstep'][r] if r>=0 else (tm[j]-tm[j-1])/.01 if j else 0.
                    age=(tm[j]-tm[a[0]])*1000.;anc=[];aa=gi[a[0]]
                    for mean,raw in ((ctx.mb,ctx.rb),(ctx.me,ctx.re)):
                        ratio=np.log(raw[g]/raw[aa]) if raw[g]>0 and raw[aa]>0 else np.nan
                        anc.extend([mean[aa],mean[g]-mean[aa],ratio])
                    tx=np.r_[dt,age,h,gp-h,abs(gp-h),th,ctx.f8[g],anc][None]
                    if not (family.startswith('LSTM') or family=='TCN') or hybrid:
                        model=models.get('GPfast' if hybrid else family);delta=tree_prediction(model,tx)[0] if model is not None else 0.
                        if family=='D':delta*=ctx.profile['scale'][np.digitize(age,[15,55,105,305,655,1005],right=True)]
                        gp_preds[j]=gp+delta
                        if family=='hold':gp_preds[j]=h
        if do_numeric:
            if family.startswith('LSTM') or family=='TCN' or hybrid:
                model=models['LSTM' if hybrid else family]
                values=neural_forward(model,np.array(xx),anchor=family=='LSTM_anchor',tcn=family=='TCN')*ctx.stats['ti_sd']+ctx.stats['ti_mu']
                if hybrid:
                    for j,tree in gp_preds.items():
                        age=z['age'][offset+j]/1000.;w=.5 if family=='blend_half' else np.clip((age-.1)/.4,0,1)
                        if family=='LSTM_to_GP':w=1-w
                        values[j]=(1-w)*tree+w*values[j]
                    ids=np.array(sorted(gp_preds))
                else:ids=np.arange(n)
                if len(ids):
                    difference=float(np.max(abs(values[ids]-pred[ids])));maximum=max(maximum,difference)
                    assert np.allclose(values[ids],pred[ids],atol=.1,rtol=1e-4),'Functional neural replay mismatch '+str(rec)+' '+str(difference)
                    numeric+=len(ids)
            elif gp_preds:
                ids=np.array(sorted(gp_preds));values=np.array([gp_preds[j] for j in ids]);difference=float(np.max(abs(values-pred[ids])))
                maximum=max(maximum,difference);assert np.allclose(values,pred[ids],atol=1e-6,rtol=1e-10),'Scalar/tree replay mismatch '+str(difference)
                numeric+=len(ids)
            checked+=1
        offset+=n
    assert offset==len(z['gi'])
    return {'all_grid_rows':offset,'numeric_rows':numeric,'numeric_segments':checked,'maximum_difference_eV':maximum}

def main():
    C.env();receipt=C.load(C.OUT/'replay_complete.json');assert receipt['sources']==C.sources()
    for rel,h in receipt['inputs'].items():assert C.sha(C.ROOT/rel)==h
    ctx=D.Context();checks={}
    for unit in C.UNITS:
        segments=ctx.unit(unit);models=ctx.models(unit)
        for rec in (v for v in receipt['files'] if v['unit']==unit):
            key='|'.join(rec[k] for k in ('unit','scenario','policy','family'));checks[key]=verify_file(ctx,segments,models,rec)
            C.progress('independent_replay',unit=unit,scenario=rec['scenario'],policy=rec['policy'],family=rec['family'])
    # Independent result/support/statistic implementation. Different aggregation from producer.
    report=C.load(C.OUT/'readout.json');R=ctx.R;sets=ctx.ctx.S;statistics=0
    for key,r in report['results'].items():
        if r['status']!='EVALUATED':continue
        unit,scenario,target,scope=key.split('|');items=[v for v in receipt['files'] if v['unit']==unit and v['scenario']==scenario]
        vals=[dict(np.load(C.ROOT/v['path'])) for v in items];base=vals[0];rows=base['row'];safe=np.maximum(rows,0)
        phase=base['phase'];mask={'all':phase>=0,'blackout':phase==1,'recovery':phase>=5,'return_first':phase==5,'return_later':phase>=6}.get(scope)
        if mask is None:mask=phase==next(k for k,v in C.PHASES.items() if v==scope)
        take=np.flatnonzero(mask&(rows>=0)&sets['common_'+target][safe]&np.isfinite(R['tg_'+target][safe]))
        assert len(take)==r['rows'];rr=rows[take];groups,inv=np.unique(R['clus'][rr],return_inverse=True)
        counts=np.zeros(len(groups));np.add.at(counts,inv,1)
        sums=np.column_stack([np.bincount(inv,weights=(v['prediction'][take]-R['tg_'+target][rr])**2,minlength=len(groups)) for v in vals])
        point=sums.sum(0)/counts.sum();rng=np.random.default_rng(r['seed']);samples=[]
        for _ in range(40):
            w=rng.multinomial(len(groups),np.repeat(1/len(groups),len(groups)),size=500);samples.append(np.einsum('bg,gm->bm',w,sums)/(w@counts)[:,None])
        samples=np.concatenate(samples);ci=np.percentile(samples,[2.5,97.5],axis=0)
        for j,name in enumerate(r['names']):
            assert np.isclose(point[j],r['metrics'][name]['MSE_eV2'],rtol=1e-10)
            assert np.allclose(ci[:,j],r['metrics'][name]['MSE_ci95'],rtol=1e-9,atol=1e-6)
        for pair,v in r['contrasts'].items():
            a,b=pair.split('_vs_');ia,ib=r['names'].index(a),r['names'].index(b)
            q=np.percentile(100*(samples[:,ia]/samples[:,ib]-1),[2.5,97.5])
            assert np.allclose(q,v['ci95'],rtol=1e-8,atol=1e-8)
            assert np.isclose(100*(point[ia]/point[ib]-1),v['MSE_change_percent'],atol=1e-8)
            assert bool(q[0]>0 or q[1]<0)==v['excludes_zero'];statistics+=1
    audit={'all_pass':True,'sources':C.sources(),'report_sha256':C.sha(C.OUT/'readout.json'),'files':checks,'independent_contrasts':statistics,
        'scope':'Every-grid buffer/provenance reconstruction; first two length>=150 segments functional neural equations and sampled scalar GP/numeric trees per replay; every reported interval independently recomputed. Fast window builder reused. No optimizer/refit or formal stability audit.'}
    C.save(C.OUT/'audit.json',audit)
    doc=C.ROOT/'docs/paper/b133_recursive.json';C.save(doc,report)
    lines=['# B133 recursive operation','',report['scope'],'','All four designs reported separately; focused/anchor LSTM outside V1 NOT RUN. Negative MSE change means smaller MSE.','',
        '| Scope | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for key,r in report['results'].items():
        if r['status']!='EVALUATED':lines.append('| '+key+' | '+r['status']+' | - | - | - |');continue
        for pair,v in r['contrasts'].items():lines.append(f"| {key} | {pair} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['',*report['limits']]
    (C.ROOT/'docs/paper/b133_recursive.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (C.ROOT/'docs/paper/b133_checks.md').write_text('# B133 independent audit\n\n'+C.json.dumps(audit,indent=2)+'\n',encoding='utf8')
    C.progress('verified_complete',contrasts=statistics)
if __name__=='__main__':main()
