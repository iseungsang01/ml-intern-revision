"""Independent raw-input clock, dense linear solve and MSE-point replay, all VAL rows.

Does not independently repeat the bootstrap or neighbour/hyperparameter selection in B129.
"""
import json
import model130 as C
import numpy as np
def independent_clock(G,norm,nb,ne):
    x=G['fast'][:,:nb+ne].astype('float64')
    z=(x-np.array(norm['mu']))/np.array(norm['sd'])
    level=np.c_[z[:,:nb].mean(1),z[:,nb:nb+ne].mean(1)]
    same=np.r_[False,(G['fidx'][1:]==G['fidx'][:-1])&(G['seg'][1:]==G['seg'][:-1])]
    delta=np.r_[0.,np.diff(G['time'])];raw=np.zeros(len(x))
    good=np.flatnonzero(same)
    raw[good]=.5*(np.abs(level[good,0]-level[good-1,0])+np.abs(level[good,1]-level[good-1,1]))*.01/delta[good]
    phi=np.clip(raw/norm['positive_TRAIN_increment_median'],0.,5.)
    starts=np.flatnonzero(~same);ends=np.r_[starts[1:],len(x)]
    constant=G['time'].astype('float64').copy();activity=constant.copy()
    for a,b in zip(starts,ends):
        activity[a:b]=G['time'][a]+np.cumsum(delta[a:b]*(1+phi[a:b])*np.r_[0.,np.ones(b-a-1)])
        constant[a:b]=G['time'][a]+(G['time'][a:b]-G['time'][a])*(1+norm['constant_rate'])
    return phi,constant,activity
def dense_w(t,q,ell,noise):
    d=np.abs(np.subtract.outer(t,t));r=np.sqrt(3.)*d/ell
    A=(1+r)*np.exp(-r);A[np.diag_indices(len(t))]+=noise+1e-8
    rstar=np.sqrt(3.)*np.abs(t-q)/ell
    return np.linalg.solve(A,(1+rstar)*np.exp(-rstar))
def main():
    C.env();sources=C.sources();result=C.P.load_json(C.DOC);assert sources==result['sources']
    for rel,h in result['inputs_sha256'].items():assert C.sha(C.ROOT/rel)==h,'Input drift: '+rel
    import common75 as K
    G=dict(np.load(C.P.GRID_NPZ,allow_pickle=False));R=dict(np.load(C.P.ROWS_NPZ,allow_pickle=False))
    checks=[];maxpred=0.;maxclock=0.
    data={}
    for unit in C.UNITS:
        norm=result['normalization_and_qualification'][unit]['normalization'];train=np.isin(G['fidx'],norm['TRAIN_files'])
        manifest=C.P.load_json(C.ROOT/'data/.b94/confirm'/f'{unit}__1701__TX/manifest.json')
        assert manifest['train']==norm['TRAIN_files'] and not (set(manifest['train'])&set(manifest['val']))
        prov=C.P.load_json(C.ROOT/'data/.b105/provenance.json')
        assert C.hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()==prov['prepared'][unit]['manifest_hash']
        fit=G['fast'][train,:K.C.NB+K.C.NE].astype('float64')
        mu=np.sum(fit,axis=0)/len(fit);sd=np.sqrt(np.sum((fit-mu)**2,axis=0)/len(fit));sd=np.where(sd>1e-12,sd,1.)
        assert np.allclose(mu,norm['mu'],atol=1e-12,rtol=1e-10) and np.allclose(sd,norm['sd'],atol=1e-12,rtol=1e-10)
        phi,tc,ta=independent_clock(G,norm,K.C.NB,K.C.NE)
        clock=np.load(C.OUT/f'{unit}_clock.npz',allow_pickle=False)
        for key,x in [('phi',phi),('constant',tc),('activity',ta)]:
            err=float(np.max(np.abs(x-clock[key])));maxclock=max(maxclock,err)
            assert np.allclose(x,clock[key],atol=1e-10,rtol=1e-10),(unit,key,err)
        # Independent raw-prefix replay, with normalization held fixed as at deployment.
        end=int(result['normalization_and_qualification'][unit]['real_prefix_rows'])
        prefix={k:v[:end] for k,v in G.items() if k in ('fast','time','fidx','seg')}
        pp,pc,pa=independent_clock(prefix,norm,K.C.NB,K.C.NE)
        assert np.array_equal(pp,phi[:end]) and np.array_equal(pc,tc[:end]) and np.array_equal(pa,ta[:end])
        same=np.r_[False,(G['fidx'][1:]==G['fidx'][:-1])&(G['seg'][1:]==G['seg'][:-1])]
        # Recover the unclipped positive increment scale on TRAIN, without invoking producer normalization.
        z=(G['fast'][:,:K.C.NB+K.C.NE].astype('float64')-mu)/sd
        lv=np.c_[z[:,:K.C.NB].mean(1),z[:,K.C.NB:K.C.NB+K.C.NE].mean(1)]
        raw=np.zeros(len(z));ix=np.flatnonzero(same)
        raw[ix]=np.abs(lv[ix]-lv[ix-1]).mean(1)*.01/(G['time'][ix]-G['time'][ix-1])
        scale=float(np.median(raw[train&same&(raw>1e-12)]))
        assert np.isclose(scale,norm['positive_TRAIN_increment_median'],atol=1e-12,rtol=1e-10)
        dt=np.r_[0.,np.diff(G['time'])]
        assert np.isclose(np.average(phi[train&same],weights=dt[train&same]),norm['constant_rate'],atol=1e-12,rtol=1e-10)
        for rec in (v for v in result['cells'] if v['unit']==unit):
            rule=rec['rule'];p=C.ROOT/rec['path'];assert C.sha(p)==rec['sha256']
            Z=dict(np.load(p,allow_pickle=False));A=dict(np.load(C.P.OUT/f'weights_{rule}.npz',allow_pickle=False))
            rows=Z['idx'];assert np.array_equal(Z['truth'],R['tg_F'][rows]) and np.array_equal(Z['cluster'],R['clus'][rows])
            assert np.isin(R['fidx'][rows],manifest['val']).all()
            pos=np.searchsorted(A['U'],rows);assert np.array_equal(A['U'][pos],rows)
            tx=np.load(C.P.TREES/unit/f'{rule}__F__val.npz',allow_pickle=False)
            order=np.argsort(tx['idx']);tp=order[np.searchsorted(tx['idx'][order],rows)];assert np.array_equal(tx['idx'][tp],rows)
            est=tx['est'];est=est[:,0] if est.ndim==2 else est
            assert np.array_equal(est[tp],Z['prediction'][:,6])
            for j,(r,pj) in enumerate(zip(rows,pos)):
                if not np.isfinite(A['ls'][pj]):expected=np.repeat(A['pred_w'][pj],6)
                else:
                    nb=A['nbr'][pj];nb=nb[nb>=0];q=int(R['gi'][r]);y=G['ti'][nb]
                    assert len(nb)<=16 and (nb<q).all() and np.all(G['seg'][nb]==G['seg'][q])
                    expected=[]
                    for prior in (float(y.mean()),float(A['H'][pj])):
                        for t in (G['time'],tc,ta):
                            w=dense_w(t[nb],t[q],A['ls'][pj],A['noise'][pj]);expected.append(prior+np.dot(w,y-prior))
                difference=float(np.max(np.abs(np.asarray(expected)-Z['prediction'][j,:6])))
                maxpred=max(maxpred,difference)
                assert np.allclose(expected,Z['prediction'][j,:6],atol=1e-4,rtol=1e-7),(unit,rule,j,difference)
            e=(Z['prediction']-Z['truth'][:,None])**2
            assert np.allclose(e.mean(0),[rec['MSE_eV2'][a] for a in C.ARMS],atol=.01,rtol=1e-10)
            data[(unit,rule)]=e.mean(0)
            checks.append({'unit':unit,'rule':rule,'rows':len(rows),'PASS':True})
            C.progress('independent_verify',unit=unit,rule=rule,completed=len(checks),total=28)
    for scope,contrasts in result['contrasts'].items():
        keys=[k for k in data if scope=='all' or scope==k[0] or (scope=='all_D10' and k[1]=='D10')]
        assert keys
        for name,rec in contrasts.items():
            a,b=name.split('_vs_');point=100*(np.mean([data[k][C.ARMS.index(a)] for k in keys])/np.mean([data[k][C.ARMS.index(b)] for k in keys])-1)
            assert np.isclose(point,rec['MSE_change_percent'],atol=1e-8,rtol=1e-8)
    receipt={'all_pass':True,'producer_json_sha256':C.sha(C.DOC),'sources':sources,'checks':checks,
             'max_independent_prediction_difference_eV':maxpred,'max_clock_difference_seconds':maxclock,
             'scope':'All VAL prediction rows, clock, TRAIN normalization, saved references and MSE points. Bootstrap intervals/gates and B129 neighbour/parameter choice NOT independently recomputed.'}
    C.save(C.OUT/'independent_audit.json',receipt)
    lines=['# B130 activity-clock GP readout','',result['scope'],'',result['interval_scope'],'',
       'Independent dense replay: PASS. Bootstrap intervals and neighbour/parameter selection are outside independent replay scope.',
       '', '| Scope | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for scope,cs in result['contrasts'].items():
        for key,v in cs.items():lines.append(f"| {scope} | {key} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['','## Fixed exploratory continuation gates','',json.dumps(result['gates'],indent=2),'',
       'Negative MSE change denotes lower MSE. No algorithm novelty, transport identification, calibrated uncertainty or latency claim. Failure applies to this fixed activity/strength/frozen-parameter experiment only.']
    C.P.save_text(C.ROOT/'docs/paper/b130_activity_clock.md','\n'.join(lines)+'\n')
    C.P.save_text(C.ROOT/'docs/paper/b130_checks.md','# B130 independent checks\n\n'+json.dumps(receipt,indent=2)+'\n')
    C.progress('verified_complete',all_pass=True)
if __name__=='__main__':main()
