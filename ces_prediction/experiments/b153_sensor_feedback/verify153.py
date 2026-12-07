"""Independent support/source-time, CPU replay and paired statistics audit."""
import sys,bisect,math
import common153 as C
import run153 as R
sys.path.insert(0,str(C.P.S.HERE));sys.path.insert(0,str(C.P.HERE))
from verify150 import audit_statistics
from verify152 import equivalent
O=C.O;np=C.np;torch=C.torch

def main():
    C.pins();receipt=C.sources();report=O.load(C.OUT/'report.json');assert receipt==report['sources'];ctx=O.D.Context();checks={}
    for unit in C.UNITS:
        C.status('independent_CPU_replay',unit);folder=C.OUT/unit;info=O.load(folder/'input.json');done=O.load(folder/'fits_complete.json');history=O.load(folder/'history.json');assert done['sources']==receipt and len(history)==C.EPOCHS
        for field,file in [('input','input.json'),('history','history.json'),('identity','TRAIN_identity.npz')]:assert O.sha(folder/file)==done[field+'_sha256']
        for epoch,h in enumerate(history):
            assert h['epoch']==epoch+1 and set(h['counts'])==set(info['arms']) and all(v==info['TRAIN_rows'] for v in h['counts'].values())
            assert len(set(h['updates'].values()))==1 and np.isclose(h['lr'],1e-6+(1e-5-1e-6)*(1+math.cos(math.pi*epoch/(C.EPOCHS-1)))/2,rtol=1e-12)
        assert set(done['checkpoints'])=={arm+'_e'+str(e) for arm in info['arms'] for e in C.CHECKPOINTS}
        ctx.unit(unit)
        for item in info['Mirnov_files'].values():assert O.sha(C.ROOT/item['path'])==item['sha256']
        train=C.P.N.build(ctx,'train');identity=dict(np.load(folder/'TRAIN_identity.npz'));assert np.array_equal(identity['gi'],train['gi'][train['eligible']]) and np.array_equal(identity['groups'],train['groups'][train['eligible']])
        a,_,mcfiles=C.build(ctx,'val',info['Mirnov_stats']);art=report['artifacts'][unit]
        for field,file in [('prediction','VAL_predictions.npz'),('support','VAL_support.npz'),('sensor_sources','VAL_sensor_sources.npz'),('Mirnov','VAL_Mirnov_files.json')]:assert O.sha(folder/file)==art[field+'_sha256']
        assert mcfiles==O.load(folder/'VAL_Mirnov_files.json');stored=dict(np.load(folder/'VAL_support.npz'));pred=dict(np.load(folder/'VAL_predictions.npz'));sources=dict(np.load(folder/'VAL_sensor_sources.npz'))
        for k in ('gi','eligible','groups','horizon'):assert np.array_equal(a[k],stored[k])
        assert np.array_equal(a['y'],stored['y'],equal_nan=True);maximum=0.
        for delay in C.DELAYS:
            suffix='_d'+str(round(delay*1000));x,mc,source=C.delayed(a,ctx,delay);independent=[]
            for start,n in a['segments']:
                start,n=int(start),int(n);tm=ctx.G['time'][a['gi'][start:start+n]].tolist()
                for t in tm:
                    j=bisect.bisect_right(tm,t-delay+1e-9)-1;independent.append(start+j if j>=0 else -1)
            assert np.array_equal(source,independent) and np.array_equal(source,sources[suffix])
            for key,h in done['checkpoints'].items():
                path=folder/(key+'.pt');assert O.sha(path)==h;arm=key.rsplit('_e',1)[0];model=C.load(unit,arm)[0];model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.eval()
                # Two real segment prefixes, independent single-step recurrence.
                for start,n in a['segments'][:2]:
                    start,n=int(start),min(int(n),160);state=None;previous=torch.zeros(1);values=[]
                    with torch.inference_mode():
                        for j in range(n):
                            q=start+j;row=np.zeros((1,35),np.float32);row[0,:13]=x[q,:13];row[0,15]=x[q,15]
                            if arm=='BES_only':row[0,9:13]=0.
                            if arm=='ECEI_only':row[0,:9]=0.
                            if arm=='history_BEMC':row[0,13:15]=mc[q,:2];row[0,19:21]=mc[q,2:]
                            if arm=='feedback_BE':row[0,16]=float(previous[0])
                            value,state=model.forward_step(torch.from_numpy(row),None if arm=='snapshot_BE' else state);previous=value[:,0];values.append(float(previous[0]))
                    actual=(pred[key+suffix][start:start+n]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'];difference=float(np.max(np.abs(actual-values)));maximum=max(maximum,difference);assert np.allclose(actual,values,atol=1e-4,rtol=1e-4)
        prior=C.P.P.OUT/unit/'VAL_ZERO.npz';assert O.sha(prior)==art['B151_ZERO_sha256'];old=dict(np.load(prior))
        for name in ('TCN','LSTM','Mixer',*C.P.P.NAMES):assert np.array_equal(pred['B151_'+name],old[name])
        audit_statistics(unit,a,pred,report['results'],seed=153);parts=R.decomposition(unit,a,pred,independent=True);equivalent(parts,{key:report['descriptive_decomposition'][key] for key in parts})
        checks[unit]={'all_pass':True,'CPU_GPU_serial_normalized_max':maximum,'all_source_times_and_statistics_recalculated':True,'actual_CES_inputs':0,'NOT_RUN':info['NOT_RUN']}
    assert C.sources()==receipt
    lines=['# B153 sensor history and autonomous temperature feedback','',*report['limits'],'','| Design | Contrast (zero sensor delay, final checkpoint) | MSE change % [95% interval] | Excludes zero |','|---|---|---|---|']
    for unit in C.UNITS:
        row=report['results'][unit+'|all']
        if row['status']!='EVALUATED':continue
        for name,v in row['contrasts'].items():
            if '_e16_d0_vs_' not in name:continue
            lines.append(f"| {unit} | {name} | {v['MSE_change_percent']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['excludes_zero']} |")
    (C.ROOT/'paper/b153_sensor_feedback.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');C.P.finish(C,report,{'all_pass':True,'units':checks},'b153_sensor_feedback');print('B153 VERIFIED_COMPLETE',flush=True)

if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
