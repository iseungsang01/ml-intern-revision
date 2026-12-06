"""Discarded real-TRAIN optimizer dispatch check; no production activation."""
from pathlib import Path
import os,sys,types,time,json,traceback,copy
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_cache'));import entry as E
O=E.O;G=E.G;OUT=ROOT/'data/.elice_optimizer/probe1'


def optimizer_source(code,method):
    old='torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-4)'
    assert code.count(old)==1
    return code.replace(old,old[:-1]+','+method+'=True)')


def canonical(state):
    result=copy.deepcopy(state)
    for optim in result.values():
        for group in optim['param_groups']:
            for key in ('foreach','fused'):group.pop(key,None)
    return result


def qualifier_source():
    lines=E.source.splitlines();indices=[i for i,s in enumerate(lines) if s=='        if fast:'];assert len(indices)==1
    i=indices[0];assert lines[i+1].strip()=='code = P.transform(code)'
    del lines[i];lines[i]=lines[i][4:];lines[i+1]=lines[i+1][4:];source='\n'.join(lines)
    marker='        captured, outputs, gradients = {}, [], [];filehashes={}'
    assert source.count(marker)==1
    source=source.replace(marker,'        if fast:code=optimizer_source(code,method)\n'+marker)
    marker="compare(a[0]['optimizers'], b[0]['optimizers'], 3e-5, 1e-4, 'AdamW')"
    assert source.count(marker)==1
    return source.replace(marker,"compare(canonical(a[0]['optimizers']), canonical(b[0]['optimizers']), 3e-5, 1e-4, 'AdamW excluding dispatch metadata only')")


def main():
    assert not OUT.exists(),'No blind engineering retry';OUT.mkdir(parents=True)
    O.torch.set_num_threads(1);O.torch.cuda.set_per_process_memory_fraction(.1)
    O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False;O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    source=qualifier_source();overall={};started=time.monotonic()
    for family in ('LSTM','TCN'):
        p=ROOT/'data/.b136/workflow/cache1/elice_jobs'/('V1_r2_k0_'+family)/'packet.pt'
        packet_sha=O.sha(p);job=O.torch.load(p,map_location='cpu',weights_only=False)
        for rel,h in job['sources'].items():assert O.sha(ROOT/rel)==h
        ctx=types.SimpleNamespace(**job['context']);initial=O.D.models116.LSTM() if family=='LSTM' else O.D.model105.AnchorTCN();initial.load_state_dict(job['initial_state'])
        G.GPU_CFG=job['GPU_CFG'];O.OUT=ROOT/'data/.b136'
        for method in ('foreach','fused'):
            key=family+'_'+method;folder=OUT/key;folder.mkdir();G.WORK=folder;G.PACKED_QUALIFIED={}
            ns=dict(E.namespace);ns.update(optimizer_source=optimizer_source,method=method,canonical=canonical)
            try:
                exec(compile(source,'<cached original versus discarded '+key+' TRAIN probe>','exec'),ns)
                result=ns['qualify'](ctx,initial,ctx.prepared['train']['D10'],O.torch.device('cuda'),G)
                result={**result,'family':family,'method':method,'packet_sha256':packet_sha,'production_activated':False,'optimizer_comparison_excludes_only_param_group_keys':['foreach','fused']}
            except Exception as exc:
                result={'all_pass':False,'use_packed':False,'method':method,'family':family,'error':str(exc),'traceback':traceback.format_exc(),'production_activated':False}
            O.save(folder/'result.json',result);overall[key]=result
            O.save(OUT/'progress.json',{'finished_cases':len(overall),'total':4,'updated':time.time(),'last_case':key,'elapsed_seconds':time.monotonic()-started})
            print(key+' '+json.dumps({k:result[k] for k in ('all_pass','use_packed','speed_ratio','error') if k in result}),flush=True)
    registration=HERE.parent/'PREREGISTRATION_B139.md'
    O.save(OUT/'result.json',{'cases':overall,'seconds':time.monotonic()-started,'production_activated':False,'sources':{p.relative_to(ROOT).as_posix():O.sha(p) for p in (Path(__file__),registration)}})


if __name__=='__main__':main()
