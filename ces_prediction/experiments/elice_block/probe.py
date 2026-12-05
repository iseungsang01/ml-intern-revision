"""One real-TRAIN block-versus-step qualification per family."""
from pathlib import Path
import os,sys,types,time,json,traceback
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_cache'));import entry as E
import ops
O=E.O;G=E.G;OUT=ROOT/'data/.elice_block/probe1'


def source():
    lines=E.source.splitlines();indices=[i for i,s in enumerate(lines) if s=='        if fast:'];assert len(indices)==1
    i=indices[0];assert lines[i+1].strip()=='code = P.transform(code)'
    del lines[i];lines[i]=lines[i][4:];lines[i+1]=lines[i+1][4:];code='\n'.join(lines)
    marker='        captured, outputs, gradients = {}, [], [];filehashes={}'
    assert code.count(marker)==1
    code=code.replace(marker,'        if fast:code=block_transform(code)\n'+marker)
    marker='ns.update(pack=P.pack, install_models=install, GPU_CFG=G.GPU_CFG,'
    assert code.count(marker)==1
    return code.replace(marker,marker+' chunk_forward=chunk_forward,')


def main():
    assert not OUT.exists(),'No blind probe retry';OUT.mkdir(parents=True)
    O.torch.set_num_threads(1);O.torch.cuda.set_per_process_memory_fraction(.1)
    O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False;O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
    code=source();results={};started=time.monotonic()
    for family in ('LSTM','TCN'):
        p=ROOT/'data/.b136/workflow/cache1/elice_jobs'/('V1_r2_k0_'+family)/'packet.pt';job=O.torch.load(p,map_location='cpu',weights_only=False)
        for rel,h in job['sources'].items():assert O.sha(ROOT/rel)==h
        ctx=types.SimpleNamespace(**job['context']);initial=O.D.models116.LSTM() if family=='LSTM' else O.D.model105.AnchorTCN();initial.load_state_dict(job['initial_state'])
        G.GPU_CFG=job['GPU_CFG'];O.OUT=ROOT/'data/.b136';folder=OUT/family;folder.mkdir();G.WORK=folder;G.PACKED_QUALIFIED={}
        ns=dict(E.namespace);ns.update(block_transform=ops.transform,chunk_forward=ops.chunk_forward)
        try:
            exec(compile(code,'<same causal TBPTT block versus original steps>','exec'),ns)
            result=ns['qualify'](ctx,initial,ctx.prepared['train']['D10'],O.torch.device('cuda'),G)
            result={**result,'family':family,'packet_sha256':O.sha(p),'production_activated':False}
        except Exception as exc:result={'all_pass':False,'use_packed':False,'error':str(exc),'traceback':traceback.format_exc(),'production_activated':False}
        results[family]=result;O.save(folder/'result.json',result)
        print(family+' '+json.dumps({k:result[k] for k in ('all_pass','use_packed','speed_ratio','error') if k in result}),flush=True)
    reg=HERE.parent/'PREREGISTRATION_B140.md'
    O.save(OUT/'result.json',{'families':results,'seconds':time.monotonic()-started,'sources':{p.relative_to(ROOT).as_posix():O.sha(p) for p in [*HERE.glob('*.py'),reg]},'production_activated':False})


if __name__=='__main__':main()
