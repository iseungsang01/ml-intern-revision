"""Same block candidate; time B137's fixed both-exogenous workload."""
from pathlib import Path
import sys,os,types,json,time,traceback
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_block'));import probe as B
O=B.O;G=B.G;OUT=ROOT/'data/.elice_exogenous/probe1'


def source():
    code=B.source();old='timings = [run(fast, True, True, i)[3]'
    assert code.count(old)==1
    return code.replace(old,'timings = [run(fast, False, True, i)[3]')


def main():
    assert not OUT.exists(),'No blind workload retry';OUT.mkdir(parents=True)
    O.torch.set_num_threads(1);O.torch.cuda.set_per_process_memory_fraction(.1)
    O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False;O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    code=source();results={};started=time.monotonic()
    for family in ('LSTM','TCN'):
        p=ROOT/'data/.b136/workflow/cache1/elice_jobs'/('V1_r2_k0_'+family)/'packet.pt';job=O.torch.load(p,map_location='cpu',weights_only=False)
        for rel,h in job['sources'].items():assert O.sha(ROOT/rel)==h
        ctx=types.SimpleNamespace(**job['context']);initial=O.D.models116.LSTM() if family=='LSTM' else O.D.model105.AnchorTCN();initial.load_state_dict(job['initial_state'])
        G.GPU_CFG=job['GPU_CFG'];O.OUT=ROOT/'data/.b136';folder=OUT/family;folder.mkdir();G.WORK=folder;G.PACKED_QUALIFIED={}
        ns=dict(B.E.namespace);ns.update(block_transform=B.ops.transform,chunk_forward=B.ops.chunk_forward)
        try:
            exec(compile(code,'<fixed both-exogenous warmed workload qualifier>','exec'),ns)
            result=ns['qualify'](ctx,initial,ctx.prepared['train']['D10'],O.torch.device('cuda'),G)
            result={**result,'family':family,'packet_sha256':O.sha(p),'production_activated':False,'warmed_workload':'Both exogenous, the registered B137 recipe'}
        except Exception as exc:result={'all_pass':False,'use_packed':False,'error':str(exc),'traceback':traceback.format_exc(),'production_activated':False}
        results[family]=result;O.save(folder/'result.json',result)
        print(family+' '+json.dumps({k:result[k] for k in ('all_pass','use_packed','speed_ratio','error') if k in result}),flush=True)
    O.save(OUT/'result.json',{'families':results,'seconds':time.monotonic()-started,'sources':{p.relative_to(ROOT).as_posix():O.sha(p) for p in [Path(__file__),HERE.parent/'PREREGISTRATION_B142.md']},'production_activated':False})


if __name__=='__main__':main()
