"""Resume GPU jobs with qualified deployed-step checks, avoiding legacy full conv."""
from pathlib import Path
import sys,os,argparse,time,ctypes,subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
import resume_gpu as A
BASE_WORKER=A.worker;ORIGINAL_AUTHOR_FILE=Path(A.__file__)

def worker(batch):
    sys.path.insert(0,str(HERE.parent/'gpu_transition'));import runtime_gpu as G
    original_sources=G.sources
    def sources():
        r=original_sources()
        for p in (ORIGINAL_AUTHOR_FILE,HERE.parent/'PREREGISTRATION_B135_ADDENDUM6.md',Path(__file__),HERE.parent/'PREREGISTRATION_B135_ADDENDUM7.md'):
            rel=p.relative_to(ROOT).as_posix();old=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT);assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n');r[rel]=G.O.sha(p)
        return r
    G.sources=sources
    def qualify_step(ctx,base,segments,dev):
        torch=G.O.torch;np=G.O.np;family='TCN' if hasattr(base,'blocks') else 'LSTM';selected=G.GPU_CFG[family];chosen=[]
        for s in segments:
            if len(s['gi'])>=32 and G.O.labels(ctx,s)[1][:32].any():chosen.append(s)
            if len(chosen)==2:break
        assert len(chosen)==2
        x=np.stack([s['x'][:32].copy() for s in chosen]);x[:,:,13:15]=0;x[:,:,16:]=0;yy=[];mm=[]
        for s in chosen:
            y,m=G.O.labels(ctx,s);yy.append(np.where(m[:32],(y[:32]-ctx.stats['ti_mu'])/ctx.stats['ti_sd'],0));mm.append(m[:32])
        x=torch.from_numpy(x);y=torch.tensor(np.asarray(yy),dtype=torch.float32);mask=torch.tensor(np.asarray(mm),dtype=torch.bool)
        cpu=G.Q.probe(base,x,y,mask,{'cudnn':False,'linear':False},'cpu');gpu=G.Q.probe(base,x,y,mask,selected,'cuda')
        assert torch.allclose(cpu[0],gpu[0],atol=1e-4,rtol=1e-4)
        assert cpu[1].keys()==gpu[1].keys()
        for k in cpu[1]:assert torch.allclose(cpu[1][k],gpu[1][k],atol=2e-4,rtol=2e-3),'Step gradient mismatch '+k
        for k in cpu[2]:assert torch.allclose(cpu[2][k],gpu[2][k],atol=3e-5,rtol=1e-4),'Step AdamW mismatch '+k
        G.Q.probe(base,x,y,mask,selected,'cuda',True)
        return {'actual_TRAIN_segments':2,'maximum_normalized_difference':float((cpu[0]-gpu[0]).abs().max()),'finite_backward':True,'device':str(dev),'qualified_implementation':'deployed forward_step','kernel':selected,'gradient_and_discarded_AdamW_checks':True}
    def selected_qualification(ctx,models,path):
        q=G.O.load(ROOT/'data/.b135/workflow/gpu1/qualification.json');assert q['all_pass'] and q['GPU']==G.O.torch.cuda.get_device_name(0);G.GPU_CFG=q['selected']
        details={f:qualify_step(ctx,models[f+'_B134'],ctx.prepared['train']['D10'],G.O.torch.device('cuda')) for f in ('LSTM','TCN')}
        result={'all_pass':True,'selected':q['selected'],'details':details,'GPU':q['GPU'],'original_kernel_decision_sha256':G.O.sha(ROOT/'data/.b135/workflow/gpu1/qualification.json'),'no_new_kernel_selection':True};G.O.save(path,result);return result
    G.O.T.qualify=qualify_step;G.Q.run=selected_qualification
    BASE_WORKER(batch)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--attempt',required=True);p.add_argument('--batch',choices=('B135','B136','B137'));a=p.parse_args();assert a.attempt.isdigit()
    A.ATTEMPT=a.attempt;A.QUEUE=ROOT/'data/.gpu_research_queue'/('author_resume'+a.attempt);A.worker=worker;A.__file__=str(Path(__file__))
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001) if os.name=='nt' else None
    try:worker(a.batch) if a.batch else A.queue()
    except BaseException as e:A.status('failed',error=str(e),traceback=A.traceback.format_exc());raise
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
