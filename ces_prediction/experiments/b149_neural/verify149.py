"""Independent saved-array statistics and neural checkpoint consistency audit."""
import math,zlib
import common149 as C
O=C.O;np=C.np;torch=C.torch


def statistics(unit,a,pred,results):
    names=list(pred);matrix=np.column_stack([pred[k] for k in names]);checked=0
    for scope,(lo,hi) in C.A.BINS.items():
        take=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);record=results[unit+'|'+scope]
        u,ids=np.unique(a['groups'][take],return_inverse=True);n=len(u);assert record['rows']==int(take.sum()) and record['clusters']==n
        if take.sum()<30 or n<2:assert record['status']=='NOT READ';continue
        err=matrix[take]-a['y'][take,None];sq=err**2;point=sq.mean(0);count=np.zeros(n);sums=np.zeros((n,len(names)))
        np.add.at(count,ids,1.);np.add.at(sums,ids,sq);assert np.allclose(point,sums.sum(0)/count.sum(),rtol=1e-11,atol=1e-5)
        rng=np.random.default_rng([149,zlib.crc32((unit+'|'+scope).encode())]);draw=[]
        for _ in range(40):
            w=rng.multinomial(n,np.full(n,1/n),size=500);draw.append(np.einsum('bc,cm->bm',w,sums)/np.einsum('bc,c->b',w,count)[:,None])
        draw=np.concatenate(draw)
        for j,name in enumerate(names):
            m=record['metrics'][name]
            assert np.isclose(point[j],m['MSE_eV2'],rtol=1e-11) and np.isclose(np.sqrt(point[j]),m['RMSE_eV'],rtol=1e-11)
            assert np.isclose(np.abs(err[:,j]).mean(),m['MAE_eV'],rtol=1e-11)
            assert np.isclose(err[:,j].mean(),m['bias_eV'],atol=1e-8,rtol=1e-10)
            assert np.allclose(np.percentile(draw[:,j],[2.5,97.5]),m['MSE_ci95'],atol=1e-5,rtol=1e-10)
        for pair,value in record['contrasts'].items():
            left,right=pair.split('_vs_');i,j=names.index(left),names.index(right);ci=np.percentile(100*(draw[:,i]/draw[:,j]-1),[2.5,97.5])
            assert np.isclose(100*(point[i]/point[j]-1),value['MSE_change_percent'],atol=1e-8,rtol=1e-8)
            assert np.allclose(ci,value['ci95'],atol=1e-8,rtol=1e-8) and bool(ci[0]>0 or ci[1]<0)==value['excludes_zero'];checked+=1
    return checked


def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert report['sources']==receipt
    ctx=O.D.Context();checks={};count=0
    for unit in C.UNITS:
        C.status('independent_audit',unit);folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');assert done['all_pass'] and done['sources']==receipt
        info=O.load(folder/'input.json');assert O.sha(folder/'input.json')==done['input_sha256']
        for name,key,arms in [('history.json','history_sha256',C.TCN_ARMS),('lstm_history.json','lstm_history_sha256',C.LSTM_ARMS)]:
            assert O.sha(folder/name)==done[key];history=O.load(folder/name);assert len(history)==C.EPOCHS
            for epoch,h in enumerate(history):
                assert h['epoch']==epoch+1 and all(h['counts'][arm]==info['TRAIN_rows'] for arm in arms)
                assert len({h['updates'][arm] for arm in arms})==1
                expected=1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2;assert np.isclose(h['lr'],expected,rtol=1e-12)
        expected_keys={n+'_e'+str(e) for n in C.ARMS for e in C.CHECKPOINTS};assert set(done['checkpoints'])==expected_keys
        artifact=report['artifacts'][unit]
        assert O.sha(folder/'VAL_predictions.npz')==artifact['prediction_sha256'] and O.sha(folder/'VAL_support.npz')==artifact['support_sha256']
        a=dict(np.load(folder/'VAL_support.npz'));pred=dict(np.load(folder/'VAL_predictions.npz'))
        ctx.unit(unit);real=C.build(ctx,'val')
        for k in ('gi','eligible','horizon','groups'):assert np.array_equal(real[k],a[k])
        assert np.array_equal(real['y'],a['y'],equal_nan=True)
        refs,reference_receipts=C.A.C.references(unit,real);assert reference_receipts==artifact['reference_receipts']
        for name,p in refs.items():assert np.array_equal(p,pred[name])
        segment=next(s for s in ctx.prepared['val']['D10'] if len(s['gi'])>=170)
        begin=int(np.flatnonzero(real['gi']==segment['gi'][0])[0]);length=min(180,len(segment['gi']))
        for key,h in done['checkpoints'].items():
            path=folder/(key+'.pt');assert O.sha(path)==h;name,epoch=key.rsplit('_e',1)
            m=C.Model(unit,name,'cpu');m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));m.eval();state=None;values=[]
            with torch.inference_mode():
                for j in range(begin,begin+length):
                    p,state=m.step(torch.from_numpy(real['X35'][j:j+1]),torch.from_numpy(real['slow'][j:j+1]),state);values.append(float(p[0]))
            values=np.array(values)*ctx.stats['ti_sd']+ctx.stats['ti_mu'];assert np.allclose(values,pred[key][begin:begin+length],atol=.1,rtol=1e-5)
        count+=statistics(unit,a,pred,report['results']);checks[unit]={'all_pass':True,'epochs_per_route':C.EPOCHS,'checkpoint_count':len(done['checkpoints']),'common_support':True,'full_saved_statistics_recomputed':True,'CPU_sequential_prefix_replayed_from_saved_models':True,'actual_CES_inputs':0}
    assert C.sources()==receipt
    audit={'all_pass':True,'report_sha256':O.sha(C.OUT/'report.json'),'units':checks,'independent_contrasts':count,'limits':['Optimization not independently rerun; pretrained full neural equations not independently reimplemented.','Independent statistical intervals are conditional on fixed fitted checkpoints.']}
    O.save(C.OUT/'checks.json',audit);evidence=C.ROOT/'paper/evidence';evidence.mkdir(parents=True,exist_ok=True)
    (evidence/'b149_neural.json').write_bytes((C.OUT/'report.json').read_bytes());O.save(evidence/'b149_checks.json',audit)
    lines=['# B149 long zero-CES neural training','',report['scope'],'','All four predefined checkpoints are retained in JSON. Final trajectory endpoints shown here; no VAL checkpoint selected.','', '| Design | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for unit in C.UNITS:
        for pair,v in report['results'][unit+'|all']['contrasts'].items():
            if '_e64' not in pair:continue
            lines.append(f"| {unit} | {pair} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    (C.ROOT/'paper/b149_neural.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');O.save(C.OUT/'complete.json',audit)
    print('B149 VERIFIED_COMPLETE',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
