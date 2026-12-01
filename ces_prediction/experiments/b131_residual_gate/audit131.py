"""Independent gate equations, numeric tree traversal and paired-bootstrap replay."""
import json
import common131 as C
import numpy as np,joblib
def tree_prediction(model,x):
    assert model._baseline_prediction.size==1
    result=np.full(len(x),float(model._baseline_prediction.ravel()[0]))
    for iteration in model._predictors:
        assert len(iteration)==1;nodes=iteration[0].nodes
        assert not nodes['is_categorical'].any(),'Categorical traversal not registered'
        current=np.zeros(len(x),dtype='int64')
        for _ in range(len(nodes)+1):
            active=np.flatnonzero(nodes['is_leaf'][current]==0)
            if not len(active):break
            p=nodes[current[active]];value=x[active,p['feature_idx']]
            left=np.where(np.isnan(value),p['missing_go_to_left']!=0,value<=p['num_threshold'])
            current[active]=np.where(left,p['left'],p['right'])
        assert nodes['is_leaf'][current].all()
        result+=nodes['value'][current]
    return result
def audit_gate(oof,gate):
    r=oof['rule'];weights=np.empty(len(r))
    for label in range(7):weights[r==label]=1/(7*np.sum(r==label))
    correction=oof['correction'];error=oof['truth']-oof['gp']
    den=np.dot(weights,correction**2);num=np.dot(weights,correction*error)
    constant=min(1.,max(0.,num/den)) if den>1e-20 else 1.
    assert np.isclose(constant,gate['constant'],atol=1e-12,rtol=1e-10)
    lv=np.log1p(oof['variance']/1e6);order=np.argsort(lv,kind='stable');cdf=np.cumsum(weights[order]);cdf=cdf/cdf[-1]
    edges=np.interp([.25,.5,.75],cdf,lv[order]);assert np.allclose(edges,gate['variance_edges'],atol=1e-12,rtol=1e-10)
    ab=np.digitize(oof['age'],[15.,55.,305.,655.,1005.],right=True);vb=np.digitize(lv,edges,right=True)
    ld=np.log1p(oof['dispersion']/1e6);di=np.argsort(ld,kind='stable');dc=np.cumsum(weights[di]);dc/=dc[-1]
    de=np.interp([.25,.5,.75],dc,ld[di]);assert np.allclose(de,gate['dispersion_edges'],atol=1e-12,rtol=1e-10)
    db=np.digitize(ld,de,right=True)
    ridge=.01*den;assert np.isclose(ridge,gate['ridge'],atol=1e-8,rtol=1e-10)
    for name,index,size in [('age',ab,6),('variance',vb,4),('age_dispersion',ab*4+db,24),('age_variance',ab*4+vb,24)]:
        values=[]
        for j in range(size):
            selected=index==j;d=np.dot(weights[selected],correction[selected]**2)+ridge
            n=np.dot(weights[selected],correction[selected]*error[selected])+ridge*constant
            values.append(min(1.,max(0.,n/d)) if d>1e-20 else constant)
        assert np.allclose(values,gate['weights'][name],atol=1e-10,rtol=1e-9)
        assert np.array_equal(np.bincount(index,minlength=size),gate['bin_rows'][name])
def independent_interval(cells,a,b,seed):
    groups=np.unique(np.concatenate([x['cluster'] for x in cells]));ss=[];tt=[];counts=[]
    for cell in cells:
        e=(cell['prediction']-cell['truth'][:,None])**2;idx=np.searchsorted(groups,cell['cluster'])
        left=np.zeros(len(groups));right=left.copy();number=left.copy()
        np.add.at(left,idx,e[:,a]);np.add.at(right,idx,e[:,b]);np.add.at(number,idx,1.)
        ss.append(left);tt.append(right);counts.append(number)
    ss=np.array(ss).T;tt=np.array(tt).T;counts=np.array(counts).T
    point=100*((ss.sum(0)/counts.sum(0)).mean()/(tt.sum(0)/counts.sum(0)).mean()-1)
    rng=np.random.default_rng(seed);samples=[];rejected=0
    while len(samples)<20000:
        weights=rng.multinomial(len(groups),np.repeat(1./len(groups),len(groups)),size=min(500,20000-len(samples)))
        nn=weights@counts;good=np.min(nn,axis=1)>0;rejected+=int((~good).sum())
        x=(weights[good]@ss)/nn[good];y=(weights[good]@tt)/nn[good]
        samples.extend((100*(np.mean(x,axis=1)/np.mean(y,axis=1)-1)).tolist())
    return float(point),np.percentile(samples,[2.5,97.5]),rejected
def main():
    C.env();sources=C.sources();doc=C.ROOT/'docs/paper/b131_residual_gate.json';result=C.load(doc)
    assert sources==result['sources'];inputs=result['inputs']
    for rel,h in inputs.items():assert C.sha(C.ROOT/rel)==h,'Input changed: '+rel
    for rule,rec in result['variance_caches'].items():assert C.sha(C.ROOT/rec['path'])==rec['sha256']
    import gpw129 as W
    ctx=C.SF.Ctx();R=ctx.R;G=C.SF.K.grid_lean(('time','ti','seg','off','fidx'))
    gp_checks={};maximum_tree=0.
    for rule,rec in result['variance_caches'].items():
        z=dict(np.load(C.ROOT/rec['path'],allow_pickle=False));I=C.SF.K.load_inputs(rule)
        assert np.allclose(z['prediction'],I['G'][z['U']],atol=1e-6,rtol=0)
        sample=np.linspace(0,len(z['U'])-1,min(512,len(z['U'])),dtype='int64');maximum=0.
        for p in sample:
            row=int(z['U'][p]);q=int(R['gi'][row]);neighbours=z['nbr'][p];neighbours=neighbours[neighbours>=0]
            assert (neighbours<q).all() and np.all(G['fidx'][neighbours]==G['fidx'][q]) and np.all(G['seg'][neighbours]==G['seg'][q])
            fid=int(R['fidx'][row]);lo,hi=G['off'][fid:fid+2];tm=G['time'][lo:hi];sg=G['seg'][lo:hi];local=int(q-lo)
            if rule=='S':
                gap=np.flatnonzero((np.diff(tm)>.015)&(np.diff(tm)<.045)&(sg[1:]==sg[:-1])&(sg[1:]==sg[local])&(np.arange(len(tm)-1)+1<=local))
                limit=tm[gap[-1]] if len(gap) else -np.inf
            else:limit=tm[local]-int(rule[1:])/1000.
            allowed=np.flatnonzero(np.isfinite(G['ti'][lo:hi])&(sg==sg[local])&(np.arange(len(tm))<local)&(tm<=limit+.003))
            expected_neighbors=lo+allowed[::-1][:16];assert np.array_equal(expected_neighbors,neighbours)
            cw=W.causal_weights(G['time'][neighbours],G['ti'][neighbours],G['time'][q])
            assert np.isclose(cw['pred'],z['prediction'][p],atol=1e-6,rtol=1e-10)
            expected=0.
            if cw['case']=='gp':
                grid=[(l,n) for l in (.005,.01,.02,.04,.08) for n in (1e-4,1e-3,1e-2,1e-1)]
                assert grid[z['choice'][p]]==(cw['ls'],cw['noise'])
                t=G['time'][neighbours];d=np.sqrt(3.)*np.abs(t[:,None]-t[None,:])/cw['ls']
                ds=np.sqrt(3.)*np.abs(t-G['time'][q])/cw['ls'];star=(1+ds)*np.exp(-ds)
                matrix=(1+d)*np.exp(-d)+(cw['noise']+1e-8)*np.eye(len(t))
                expected=max(0.,1-star@np.linalg.solve(matrix,star))*np.std(G['ti'][neighbours])**2
            assert np.isclose(z['dispersion'][p],np.var(G['ti'][neighbours]),atol=1e-6,rtol=1e-10)
            maximum=max(maximum,abs(expected-z['variance'][p]));assert np.isclose(expected,z['variance'][p],atol=1e-5,rtol=1e-8)
        gp_checks[rule]={'rows_mean_replayed':len(z['U']),'independent_scalar_GP_samples':len(sample),'max_variance_difference_eV2':maximum}
        C.progress('audit_GP',rule=rule)
    cell_data={}
    for unit in C.UNITS:
        folder=C.OUT/unit;m=C.manifest(unit);folds=C.load(folder/'folds.json');oof=dict(np.load(folder/'OOF.npz',allow_pickle=False))
        for name,h in result['fit_receipts'][unit].items():assert C.sha(folder/name)==h
        assert np.isin(R['fidx'][oof['idx']],m['train']).all()
        assert np.array_equal(oof['truth'],R['tg_F'][oof['idx']])
        for ri,rule in enumerate(C.RULES):
            expected=np.flatnonzero(np.isin(R['fidx'],m['train'])&ctx.S['S_F' if rule=='S' else 'common_F'])
            assert np.array_equal(expected,oof['idx'][oof['rule']==ri])
        for regime in C.REGIMES:audit_gate({**oof,'correction':oof[regime]},result['gates'][unit][regime])
        for fold,partition in enumerate(folds):
            fit=np.array(partition['fit_files']);held=np.array(partition['held_files'])
            assert set(fit)|set(held)==set(m['train']) and not set(fit)&set(held)
            assert not set(R['clus'][np.isin(R['fidx'],fit)])&set(R['clus'][np.isin(R['fidx'],held)])
            for ri,rule in enumerate(C.RULES):
                z=dict(np.load(folder/f'fold{fold}_{rule}_audit.npz',allow_pickle=False))
                assert np.isin(R['fidx'][z['idx']],held).all()
                for regime,key in [('specialized',rule),('mixture','mixture')]:
                    mod=joblib.load(folder/f'fold{fold}_{key}.joblib');assert mod.n_iter_==100
                    pred=tree_prediction(mod,z['X']);target=z['residual' if regime=='specialized' else 'mixture']
                    maximum_tree=max(maximum_tree,float(np.max(np.abs(pred-target))))
                    assert np.allclose(pred,target,atol=1e-8,rtol=1e-10)
                    select=(oof['rule']==ri)&(oof['fold']==fold);idx=oof['idx'][select]
                    pos=np.searchsorted(idx,z['idx']);assert np.array_equal(idx[pos],z['idx'])
                    assert np.allclose(pred,oof[regime][select][pos],atol=1e-8,rtol=1e-10)
        f8,mb,me=ctx.unit_arrays({'fit':m['train']})
        for rule in C.RULES:
            XS,gp=ctx.matrices(rule,f8,mb,me)
            for regime in C.REGIMES:
                rec=next(x for x in result['cells'] if (x['unit'],x['rule'],x['regime'])==(unit,rule,regime))
                assert C.sha(C.ROOT/rec['path'])==rec['sha256'];z=dict(np.load(C.ROOT/rec['path'],allow_pickle=False))
                idx=z['idx'];assert np.isin(R['fidx'][idx],m['val']).all() and np.array_equal(z['truth'],R['tg_F'][idx])
                mod=joblib.load(C.ROOT/'data/.b105/trees'/unit/f"{rule if regime=='specialized' else 'mixture'}__F.joblib")
                res=tree_prediction(mod,XS['TX'][idx]);maximum_tree=max(maximum_tree,float(np.max(np.abs(res-z['residual']))))
                assert np.allclose(res,z['residual'],atol=1e-8,rtol=1e-10)
                gate=result['gates'][unit][regime];ab=np.digitize(z['age'],[15,55,305,655,1005],right=True)
                vb=np.digitize(np.log1p(z['variance']/1e6),gate['variance_edges'],right=True)
                db=np.digitize(np.log1p(z['dispersion']/1e6),gate['dispersion_edges'],right=True)
                ws=np.c_[np.ones(len(idx)),np.repeat(gate['constant'],len(idx)),np.asarray(gate['weights']['age'])[ab],
                    np.asarray(gate['weights']['variance'])[vb],np.asarray(gate['weights']['age_dispersion'])[ab*4+db],np.asarray(gate['weights']['age_variance'])[ab*4+vb]]
                expected=np.c_[gp[idx,None]+ws*res[:,None],gp[idx]]
                assert np.allclose(expected,z['prediction'],atol=1e-6,rtol=1e-10)
                assert np.allclose(((expected-z['truth'][:,None])**2).mean(0),[rec['MSE_eV2'][a] for a in C.ARMS],atol=.001,rtol=1e-10)
                cell_data[(unit,rule,regime)]=z
        C.progress('audit_trees_and_gates',unit=unit)
    interval_count=0
    for regime,scopes in result['contrasts'].items():
        for scope,cs in scopes.items():
            cells=[z for (u,r,k),z in cell_data.items() if k==regime and (scope=='all' or scope==u or scope==u+'|'+r or (scope=='all_D10' and r=='D10'))]
            for name,rec in cs.items():
                a,b=name.split('_vs_');seed=[131,C.zlib.crc32((regime+'|'+scope+'|'+a+'|'+b).encode())]
                point,ci,rejected=independent_interval(cells,C.ARMS.index(a),C.ARMS.index(b),seed)
                assert np.isclose(point,rec['MSE_change_percent'],atol=1e-8,rtol=1e-9) and np.allclose(ci,rec['ci95'],atol=1e-8,rtol=1e-9)
                assert rejected==rec['empty_draws_rejected'];interval_count+=1
            C.progress('audit_intervals',regime=regime,scope=scope)
        cs=scopes;expected={
          'MSE_vs_raw':cs['all']['age_variance_vs_raw']['ci95'][1]<0,
          'variance_increment_over_age':cs['all']['age_variance_vs_age']['ci95'][1]<0,
          'variance_increment_over_dispersion':cs['all']['age_variance_vs_age_dispersion']['ci95'][1]<0,
          'D10_one_percent_noninferiority':cs['all_D10']['age_variance_vs_raw']['ci95'][1]<=1}
        expected['continue_candidate']=all(expected.values());assert expected==result['decisions'][regime]
    audit={'all_pass':True,'result_sha256':C.sha(doc),'sources':sources,'GP':gp_checks,'independent_tree_max_difference_eV':maximum_tree,
       'independent_intervals':interval_count,'scope':'All saved gate training equations and VAL predictions/MSE; independent numeric HGB node traversal all VAL and128 real OOF samples per fold/rule/regime. Scalar original GP and variance512 samples per rule; producer mean replay all required rows. Existing fast-feature builder reused, not independently reimplemented.'}
    C.save(C.OUT/'audit.json',audit);C.P.save_text(C.ROOT/'docs/paper/b131_checks.md','# B131 independent checks\n\n'+json.dumps(audit,indent=2)+'\n')
    lines=['# B131 TRAIN-OOF residual gate readout','',result['scope'],'',
      '| Regime | Scope | Contrast | MSE change % | Conditional 95% interval | Excludes zero |','|---|---|---|---:|---|---|']
    for regime,scopes in result['contrasts'].items():
        for scope,cs in scopes.items():
            for name,v in cs.items():lines.append(f"| {regime} | {scope} | {name} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['','Negative MSE change means lower MSE. Both regimes and all four designs reported; K10 NOT RUN. No TEST.','',
      '## Fixed exploratory continuation conditions','',json.dumps(result['decisions'],indent=2),'',*result['limits']]
    C.P.save_text(C.ROOT/'docs/paper/b131_residual_gate.md','\n'.join(lines)+'\n');C.progress('verified_complete',all_pass=True)
if __name__=='__main__':main()
