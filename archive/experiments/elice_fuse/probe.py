"""Bounded discarded real-TRAIN fused-kernel numerical and timing probe."""
from pathlib import Path
import argparse
import copy
import hashlib
import sys
import time
import types
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_cache'));import entry as E
import ops


if __name__=='__main__':
    G=E.G;O=G.O;out=ROOT/'data/.elice_fuse/probe1'
    assert not out.exists(),'No blind engineering probe retry';out.mkdir(parents=True)
    started=time.monotonic()
    try:
        O.torch.set_num_threads(1);O.torch.cuda.set_per_process_memory_fraction(.1)
        O.torch.backends.cudnn.enabled=False;O.torch.backends.cuda.matmul.allow_tf32=False
        O.torch.backends.cudnn.allow_tf32=False;O.torch.use_deterministic_algorithms(True)
        packet=ROOT/'data/.b136/workflow/cache1/elice_jobs/V1_r2_k0_TCN/packet.pt'
        job=O.torch.load(packet,map_location='cpu',weights_only=False)
        for rel,h in job['sources'].items():assert O.sha(ROOT/rel)==h
        G.GPU_CFG=job['GPU_CFG'];G.WORK=out;G.PACKED_QUALIFIED={};O.OUT=ROOT/'data/.b136'
        ctx=types.SimpleNamespace(**job['context']);initial=O.D.model105.AnchorTCN();initial.load_state_dict(job['initial_state'])
        source=E.source
        lines=source.splitlines();indices=[i for i,s in enumerate(lines) if s=='        if fast:'];assert len(indices)==1
        i=indices[0];assert lines[i+1].strip()=='code = P.transform(code)'
        del lines[i];lines[i]=lines[i][4:];lines[i+1]=lines[i+1][4:];source='\n'.join(lines)
        old='            G.install_models(models, family)';assert source.count(old)==1
        source=source.replace(old,old+'\n            if fast:fused_install(models)')
        ns=dict(E.namespace);ns['fused_install']=ops.install
        exec(compile(source,'<fused versus cached-original discarded TRAIN probe>','exec'),ns)
        result=ns['qualify'](ctx,initial,ctx.prepared['train']['D10'],O.torch.device('cuda'),G)
        result={**result,'scope':'Deterministic norm+GELU compile versus identical cached original, native dropout outside compile','compile_and_probe_seconds':time.monotonic()-started,'source_files':{p.relative_to(ROOT).as_posix():O.sha(p) for p in HERE.glob('*.py')},'production_activated':False}
        O.save(out/'result.json',result);print('Fused TRAIN probe completed; speed_ratio='+str(result['speed_ratio']),flush=True)
    except BaseException as exc:
        import traceback
        O.save(out/'failure.json',{'all_pass':False,'error':str(exc),'traceback':traceback.format_exc(),'elapsed_seconds':time.monotonic()-started,'production_activated':False});raise
