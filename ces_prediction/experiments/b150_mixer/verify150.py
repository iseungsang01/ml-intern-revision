"""Independent NumPy full-model replay and saved-array statistical audit."""
import math,zlib
import common150 as C
O=C.O;np=C.np;torch=C.torch


def audit_statistics(unit,a,pred,results,seed=150):
    names=list(pred);mat=np.column_stack([pred[k] for k in names]);total=0
    for scope,(lo,hi) in C.P.A.BINS.items():
        take=a['eligible']&(a['horizon']>=lo)&(a['horizon']<hi);key=unit+'|'+scope;r=results[key];unique,ids=np.unique(a['groups'][take],return_inverse=True);n=len(unique)
        assert r['rows']==int(take.sum()) and r['clusters']==n
        if take.sum()<30 or n<2:assert r['status']=='NOT READ';continue
        error=mat[take]-a['y'][take,None];sq=error**2;point=sq.mean(0);count=np.zeros(n);sums=np.zeros((n,len(names)))
        np.add.at(count,ids,1.);np.add.at(sums,ids,sq);assert np.allclose(point,sums.sum(0)/count.sum(),atol=1e-5,rtol=1e-11)
        rng=np.random.default_rng([seed,zlib.crc32(key.encode())]);draw=[]
        for _ in range(40):
            w=rng.multinomial(n,np.repeat(1/n,n),size=500);draw.append(np.einsum('bc,cm->bm',w,sums)/np.einsum('bc,c->b',w,count)[:,None])
        draw=np.concatenate(draw)
        for j,name in enumerate(names):
            m=r['metrics'][name]
            assert np.isclose(point[j],m['MSE_eV2'],rtol=1e-11) and np.isclose(np.sqrt(point[j]),m['RMSE_eV'],rtol=1e-11)
            assert np.isclose(np.abs(error[:,j]).mean(),m['MAE_eV'],rtol=1e-11) and np.isclose(error[:,j].mean(),m['bias_eV'],atol=1e-8,rtol=1e-10)
            assert np.allclose(np.percentile(draw[:,j],[2.5,97.5]),m['MSE_ci95'],atol=1e-5,rtol=1e-10)
        for pair,v in r['contrasts'].items():
            left,right=pair.split('_vs_');i,j=names.index(left),names.index(right);ci=np.percentile(100*(draw[:,i]/draw[:,j]-1),[2.5,97.5])
            assert np.isclose(100*(point[i]/point[j]-1),v['MSE_change_percent'],atol=1e-8,rtol=1e-8)
            assert np.allclose(ci,v['ci95'],atol=1e-8,rtol=1e-8) and bool(ci[0]>0 or ci[1]<0)==v['excludes_zero'];total+=1
    return total


def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert report['sources']==receipt;ctx=O.D.Context();checks={};total=0
    for unit in C.UNITS:
        C.status('independent_numpy_replay',unit);folder=C.OUT/unit;done=O.load(folder/'fits_complete.json');info=O.load(folder/'input.json');history=O.load(folder/'history.json')
        assert done['all_pass'] and done['sources']==receipt and len(history)==C.EPOCHS
        assert O.sha(folder/'history.json')==done['history_sha256'] and O.sha(folder/'input.json')==done['input_sha256']
        assert O.sha(folder/'TRAIN_identity.npz')==info['identity_sha256']
        for epoch,h in enumerate(history):
            assert h['epoch']==epoch+1 and h['rows']==info['TRAIN_rows'] and h['updates']==(epoch+1)*int(np.ceil(info['TRAIN_rows']/256))
            lr=1e-5+(1e-3-1e-5)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2;assert np.isclose(lr,h['lr'],rtol=1e-12)
        assert set(done['checkpoints'])=={'Mixer_e'+str(e) for e in C.CHECKPOINTS}
        artifact=report['artifacts'][unit];assert O.sha(folder/'VAL_predictions.npz')==artifact['prediction_sha256'] and O.sha(folder/'VAL_support.npz')==artifact['support_sha256']
        ctx.unit(unit);a=C.build(ctx,'val');support=dict(np.load(folder/'VAL_support.npz'));pred=dict(np.load(folder/'VAL_predictions.npz'))
        for k in ('gi','eligible','groups','horizon'):assert np.array_equal(support[k],a[k])
        assert np.array_equal(a['y'],support['y'],equal_nan=True)
        refs,ref_receipt=C.P.A.C.references(unit,a);assert ref_receipt==artifact['reference_receipts']
        for name,p in refs.items():assert np.array_equal(p,pred[name])
        prior=C.P.OUT/unit/'VAL_predictions.npz';assert O.sha(prior)==artifact['B149_prediction_sha256'];old=dict(np.load(prior))
        for name in C.P.ARMS:assert np.array_equal(old[name+'_e64'],pred['B149_'+name])
        differences={}
        for key,h in done['checkpoints'].items():
            path=folder/(key+'.pt');assert O.sha(path)==h;model=C.Mixer(unit).eval();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));maximum=0.
            for start in range(0,len(a['gi']),128):
                ids=np.arange(start,min(len(a['gi']),start+128));x=C.windows(a['X'],a['start'],ids);p=C.numpy_forward(model,x)
                actual=(pred[key][ids]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];assert np.allclose(p,actual,atol=1e-4,rtol=1e-4);maximum=max(maximum,float(np.max(np.abs(p-actual))))
            differences[key]=maximum
        total+=audit_statistics(unit,a,pred,report['results']);checks[unit]={'all_pass':True,'full_VAL_NumPy_normalized_max_difference':differences,'epochs':C.EPOCHS,'actual_CES_inputs':0,'original_common_support':True}
    assert C.sources()==receipt
    audit={'all_pass':True,'report_sha256':O.sha(C.OUT/'report.json'),'units':checks,'independent_contrasts':total,'limits':['Optimization not independently rerun.','Model-family/epoch budget differs from fixed pretrained references.']}
    O.save(C.OUT/'checks.json',audit);evidence=C.ROOT/'paper/evidence';evidence.mkdir(parents=True,exist_ok=True)
    (evidence/'b150_mixer.json').write_bytes((C.OUT/'report.json').read_bytes());O.save(evidence/'b150_checks.json',audit)
    lines=['# B150 TSMixer-style zero-CES results','',report['scope'],'','All fixed checkpoints are retained in JSON; final128 shown. No VAL-selected checkpoint.','', '| Design | Contrast | MSE change % | 95% interval | Excludes zero |','|---|---|---:|---|---|']
    for unit in C.UNITS:
        for pair,v in report['results'][unit+'|all']['contrasts'].items():
            if not pair.startswith('Mixer_e128'):continue
            lines.append(f"| {unit} | {pair} | {v['MSE_change_percent']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    (C.ROOT/'paper/b150_mixer.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');O.save(C.OUT/'complete.json',audit);print('B150 VERIFIED_COMPLETE',flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
