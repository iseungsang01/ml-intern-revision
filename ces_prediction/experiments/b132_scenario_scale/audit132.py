"""Independent TRAIN scale, tree traversal, K10 boundary and interval checks."""
import common132 as C
import numpy as np,joblib
from audit131 import tree_prediction,independent_interval
def main():
    C.env();sources=C.sources();path=C.ROOT/'docs/paper/b132_scenario_scale.json';r=C.load(path);assert sources==r['sources']
    for name,h in r['inputs'].items():assert C.sha(C.ROOT/name)==h
    ctx=C.P.SF.Ctx();R=ctx.R;checked_cells={};max_model_error=0.;k10_samples=0
    G=C.P.SF.K.grid_lean(('time','ti','seg','fidx','grow','off'))
    import gpw129 as W
    for unit in C.UNITS:
        m=C.P.manifest(unit);folder=C.OUT/unit;old=C.ROOT/'data/.b105/trees'/unit
        for name,h in r['fit_receipts'][unit].items():assert C.sha(folder/name)==h
        z=dict(np.load(folder/'TRAIN_profile.npz',allow_pickle=False));train=np.isin(R['fidx'],m['train']);val=np.isin(R['fidx'],m['val'])
        error=[];age=[];weight=[]
        for i,rule in enumerate(C.TRAIN_RULES):
            I=C.P.SF.K.load_inputs(rule);mask=ctx.S['S_F' if rule=='S' else 'common_F'];idx=z[f'idx_{i}']
            assert np.array_equal(idx,np.flatnonzero(train&mask))
            assert np.array_equal(z[f'age_{i}'],I['age'][idx]) and np.array_equal(z[f'y_{i}'],R['tg_F'][idx]-I['G'][idx])
            error.extend(z[f'y_{i}']);age.extend(z[f'age_{i}']);weight.extend(np.repeat(1/(7*len(idx)),len(idx)))
        error=np.asarray(error);age=np.asarray(age);weight=np.asarray(weight);risk=np.dot(weight,error**2)
        bins=np.digitize(age,[15,55,105,305,655,1005],right=True);scale=[];profile=r['profiles'][unit]
        for j in range(7):
            sel=bins==j;mass=weight[sel].sum();ss=np.dot(weight[sel],error[sel]**2)
            scale.append(np.sqrt(np.clip((ss+.01*risk)/(mass+.01)/risk,.01,100)))
            assert np.isclose(mass,profile['bin_weight'][j],atol=1e-12,rtol=1e-10)
            assert np.isclose(ss,profile['bin_GP_squared_error_sum'][j],atol=1e-5,rtol=1e-10)
            assert int(sel.sum())==profile['bin_rows'][j]
        assert np.allclose(scale,profile['scale'],atol=1e-10,rtol=1e-9)
        data=[v for v in r['cells'] if v['unit']==unit];common=None
        for rec in data:
            q=np.load(C.ROOT/rec['path'],allow_pickle=False)['idx'];common=q if common is None else np.intersect1d(common,q)
        f8,mb,me=ctx.unit_arrays({'fit':m['train']})
        models={name:joblib.load(folder/(name+'.joblib')) for name in C.ARMS if name not in ('specialized100','GP')}
        models['specializedK10']=joblib.load(folder/'specializedK10.joblib')
        for name,mod in models.items():
            assert not mod.early_stopping and mod.n_iter_==(700 if name.endswith('700') else 100)
        for rec in data:
            rule=rec['rule'];p=C.ROOT/rec['path'];assert C.sha(p)==rec['sha256'];z=dict(np.load(p,allow_pickle=False))
            xs,gp,mask,I=C.matrices(ctx,rule,f8,mb,me);idx=z['idx'];assert np.array_equal(idx,np.flatnonzero(val&mask))
            assert np.array_equal(z['truth'],R['tg_F'][idx]) and np.array_equal(z['cluster'],R['clus'][idx])
            assert np.array_equal(z['matched'],np.isin(idx,common)) and np.array_equal(z['age'],I['age'][idx])
            sb=np.array(scale)[np.digitize(I['age'][idx],[15,55,105,305,655,1005],right=True)]
            assert np.allclose(sb,z['scale'],atol=1e-10,rtol=1e-9)
            specialist=models['specializedK10'] if rule=='K10' else joblib.load(old/f'{rule}__F.joblib')
            pred=[]
            for name in C.ARMS:
                if name=='GP':pred.append(gp[idx]);continue
                mod=specialist if name=='specialized100' else models[name]
                residual=tree_prediction(mod,xs['TX'][idx])
                if name.startswith('normalized'):residual=residual*sb
                pred.append(gp[idx]+residual)
            expected=np.column_stack(pred);max_model_error=max(max_model_error,float(np.max(np.abs(expected-z['prediction']))))
            assert np.allclose(expected,z['prediction'],atol=1e-6,rtol=1e-10)
            assert np.allclose(((expected-z['truth'][:,None])**2).mean(0),[rec['MSE_eV2'][a] for a in C.ARMS],atol=.001,rtol=1e-9)
            checked_cells[(unit,rule)]=z
            if rule=='K10':
                # Independent nominal-frame construction for actual TRAIN and VAL query samples.
                required=np.flatnonzero((train|val)&mask);sample=required[np.linspace(0,len(required)-1,min(256,len(required)),dtype='int64')]
                for row in sample:
                    fid=int(R['fidx'][row]);lo,hi=G['off'][fid:fid+2];q=int(R['gi'][row]);segment=G['seg'][q]
                    begin=int(np.flatnonzero(G['seg'][lo:hi]==segment)[0]+lo)
                    if G['grow'][begin]==0 and begin+1<hi and G['seg'][begin+1]==segment:begin+=1
                    candidates=np.flatnonzero(np.isfinite(G['ti'][lo:hi])&(G['seg'][lo:hi]==segment)&(G['time'][lo:hi]<G['time'][q]))+lo
                    delta=G['time'][candidates]-G['time'][begin];frame=np.rint(delta/.01).astype('int64')
                    kept=candidates[(frame>=0)&(frame%10==0)&(np.abs(delta-.01*frame)<=.003)&(G['grow'][candidates]>0)&(candidates<hi-1)]
                    kept=kept[::-1][:16];assert len(kept)>0 and (kept<q).all()
                    p0=W.causal_weights(G['time'][kept],G['ti'][kept],G['time'][q])['pred']
                    assert np.isclose(p0,I['G'][row],atol=1e-6,rtol=1e-10),'K10 allowed-set GP mismatch'
                    k10_samples+=1
            C.progress('audit_predictions',unit=unit,rule=rule)
    names={'all7','all8','K10','D10','matched8'}
    names|={u+s for u in C.UNITS for s in ('_7','_8','_matched8')}
    names|={u+'|'+q for u in C.UNITS for q in C.RULES};assert names==set(r['scope_definitions'])==set(r['contrasts'])
    interval_count=0
    for scope,definition in r['scope_definitions'].items():
        if scope in ('all7','all8','matched8'):selected=[i for i,x in enumerate(r['cells']) if scope!='all7' or x['rule']!='K10']
        elif scope in ('K10','D10'):selected=[i for i,x in enumerate(r['cells']) if x['rule']==scope]
        elif '|' in scope:
            u,q=scope.split('|');selected=[i for i,x in enumerate(r['cells']) if (x['unit'],x['rule'])==(u,q)]
        else:
            u=scope.removesuffix('_matched8') if scope.endswith('_matched8') else scope[:-2]
            selected=[i for i,x in enumerate(r['cells']) if x['unit']==u and (not scope.endswith('_7') or x['rule']!='K10')]
        matched=scope=='matched8' or scope.endswith('_matched8')
        assert selected==definition['cells'] and matched==definition['matched']
        values=[]
        for i in selected:
            rec=r['cells'][i];z=checked_cells[(rec['unit'],rec['rule'])]
            values.append({k:v[z['matched']] for k,v in z.items()} if matched else z)
        assert definition['rows']==[len(v['idx']) for v in values]
        if any(len(v['idx'])<30 or len(np.unique(v['cluster']))<2 for v in values):assert r['contrasts'][scope]['status'].startswith('NOT READ');continue
        for name,rec in r['contrasts'][scope].items():
            a,b=name.split('_vs_');seed=[132,C.P.zlib.crc32((scope+'|'+a+'|'+b).encode())]
            point,ci,rejected=independent_interval(values,C.ARMS.index(a),C.ARMS.index(b),seed)
            assert np.isclose(point,rec['MSE_change_percent'],atol=1e-8,rtol=1e-9) and np.allclose(ci,rec['ci95'],atol=1e-8,rtol=1e-9)
            assert rejected==rec['empty_draws_rejected'];interval_count+=1
        C.progress('audit_intervals',scope=scope)
    for budget in (100,700):
        n='normalized'+str(budget);base='mixture'+str(budget);cs=r['contrasts']
        d={'improves_same_budget_shared':cs['all7'][n+'_vs_'+base]['ci95'][1]<0,
           'improves_original_specialists':cs['all7'][n+'_vs_specialized100']['ci95'][1]<0,
           'D10_one_percent_noninferiority':cs['D10'][n+'_vs_specialized100']['ci95'][1]<=1,
           'K10_transfer_improvement':cs['K10'][n+'_vs_'+base]['ci95'][1]<0}
        d['continue_candidate']=all(d.values());assert d==r['decisions'][n]
    assert C.sources()==sources
    audit={'all_pass':True,'result_sha256':C.sha(path),'sources':sources,'K10_scalar_allowed_set_samples':k10_samples,
        'independent_intervals':interval_count,'max_prediction_difference_eV':max_model_error,
        'scope':'TRAIN profile equations/support, all VAL numeric HGB traversal and output scaling, scope/common-row construction, every contrast interval and decision. Existing fast-feature builder reused; training optimizer not independently reimplemented.'}
    C.save(C.OUT/'audit.json',audit);C.P.P.save_text(C.ROOT/'docs/paper/b132_checks.md','# B132 independent checks\n\n'+C.json.dumps(audit,indent=2)+'\n')
    lines=['# B132 scenario residual scale readout','',r['scope'],'',
        'all7 preserves original seven conditions. all8 adds K10 using fixed B78 support; matched8 fixes scored rows across all eight. Negative change means lower MSE.',
        '', '| Scope | Contrast | MSE change % | Conditional 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for scope,cs in r['contrasts'].items():
        if 'status' in cs:lines.append('| '+scope+' | '+cs['status']+' | - | - | - |');continue
        for name,v in cs.items():lines.append(f"| {scope} | {name} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['','## Fixed exploratory continuation conditions','',C.json.dumps(r['decisions'],indent=2),'',*r['limits']]
    C.P.P.save_text(C.ROOT/'docs/paper/b132_scenario_scale.md','\n'.join(lines)+'\n');C.progress('verified_complete',all_pass=True)
if __name__=='__main__':main()
