"""Independent NumPy simplex/gate fusion and paired-statistics audit."""
import common151 as C
from verify150 import audit_statistics
O=C.O;np=C.np;torch=C.torch


def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert report['sources']==receipt;checks={};count=0;grid=O.D.Context().G
    for unit in C.UNITS:
        C.status('independent_audit',unit);folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');assert done['all_pass'] and done['sources']==receipt
        assert O.sha(folder/'gate.pt')==done['gate_sha256'] and O.sha(folder/'TRAIN_gate.npz')==done['TRAIN_gate_sha256']
        a=dict(np.load(folder/'TRAIN_gate.npz'));groups=a['groups'];order=np.random.default_rng([151,C.UNITS.index(unit)]).permutation(np.unique(groups));cal=np.isin(groups,order[:max(1,int(np.ceil(.2*len(order))))])
        assert np.array_equal(cal,a['calibration']) and not set(groups[cal])&set(groups[~cal]);assert np.allclose(a['X'].mean(0),a['mu'])
        expected_sd=a['X'].std(0);expected_sd[expected_sd<1e-8]=1.;assert np.allclose(expected_sd,a['sd'])
        assert np.all(a['rule']>=-1e-8) and np.allclose(a['rule'].sum(1),1.,atol=1e-8) and a['rule'][0,3]==0
        recomputed=C.simplex(a['experts'],a['y'],a['has']);assert np.allclose(recomputed,a['rule'],atol=1e-7,rtol=1e-7)
        best=float('inf');selected=0
        for h in done['selection']:
            if h['calibration_MSE']<best-1e-6:best=h['calibration_MSE'];selected=h['epoch']
        assert selected==done['selected_epoch']==len(done['refit']);assert len(done['selection'])==64
        assert all(h['rows']==len(a['y']) for h in done['refit'])
        for rel,h in done['expert_hashes'].items():assert O.sha(C.ROOT/rel)==h
        model=C.Gate(unit).eval();model.load_state_dict(torch.load(folder/'gate.pt',map_location='cpu',weights_only=True));stats=done['normalization']
        differences={}
        for mode in ('ZERO','ALL_CES'):
            path=folder/('VAL_'+mode+'.npz');assert O.sha(path)==report['artifacts'][unit][mode]['sha256'];v=dict(np.load(path))
            if mode=='ZERO':
                assert not v['has'].any() and (v['history_source']==-1).all() and (v['X'][:,21:]==0).all()
                assert np.array_equal(v['experts'][:,3],v['experts'][:,0])
            else:
                has=v['has'];source=v['history_source'][has];gi=v['gi'][has]
                assert (source>=0).all() and (grid['time'][source]<grid['time'][gi]).all() and np.array_equal(grid['fidx'][source],grid['fidx'][gi])
                assert not (v['eligible']&~has).any()
            independent=C.predict(v['X'],v['experts'],v['has'],a['rule'],model,a['mu'],a['sd'],numpy=True)
            pred={}
            for name,p in independent.items():
                actual=(v[name]-stats['ti_mu'])/stats['ti_sd'];assert np.allclose(actual,p,atol=1e-4,rtol=1e-4);pred[name]=v[name]
                differences[mode+'|'+name]=float(np.max(np.abs(actual-p)))
            for name in ('TCN','LSTM','Mixer')+(('GPfast',) if mode=='ALL_CES' else ()):pred[name]=v[name]
            count+=audit_statistics(unit+'|'+mode,v,pred,report['results'],seed=151)
        checks[unit]={'all_pass':True,'NumPy_full_VAL_fusion_max_normalized_difference':differences,'ZERO_no_CES_inputs':True,'ALL_CES_strict_past_sources':True,'gate_selected_epochs':selected}
    assert C.sources()==receipt
    audit={'all_pass':True,'report_sha256':O.sha(C.OUT/'report.json'),'units':checks,'independent_contrasts':count,'limits':['Expert optimization and full neural expert equations not independently rerun in this batch.','Conditional stacking calibration reuses pretrained outer-TRAIN experts.']}
    O.save(C.OUT/'checks.json',audit);evidence=C.ROOT/'paper/evidence';evidence.mkdir(parents=True,exist_ok=True)
    (evidence/'b151_fusion.json').write_bytes((C.OUT/'report.json').read_bytes());O.save(evidence/'b151_checks.json',audit)
    lines=['# B151 zero-CES / past-all-CES TCN+alpha fusion','',report['scope'],'','ZERO and ALL_CES have separate common supports; no cross-regime score pooling.','', '| Design / condition | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for unit in C.UNITS:
        for mode in ('ZERO','ALL_CES'):
            for pair,v in report['results'][unit+'|'+mode+'|all'].get('contrasts',{}).items():
                lines.append(f"| {unit} / {mode} | {pair} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    (C.ROOT/'paper/b151_fusion.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');O.save(C.OUT/'complete.json',audit);print('B151 VERIFIED_COMPLETE',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
