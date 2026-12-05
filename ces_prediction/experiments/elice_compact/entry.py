"""Future-only qualified exogenous blocks; compose frozen native/cache guards."""
from pathlib import Path
import sys,hashlib,functools
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'elice_cache'));import entry as E
sys.path.insert(0,str(HERE.parent/'elice_block'));import probe as B
P=E.P;G=E.G;O=E.O;R=P.R
BASE_CHOOSE=P.choose
REGS=('PREREGISTRATION_B140.md','PREREGISTRATION_B141.md','PREREGISTRATION_B136_ADDENDUM10.md','PREREGISTRATION_B137_ADDENDUM10.md','PREREGISTRATION_B142.md','PREREGISTRATION_B141_ADDENDUM1.md','PREREGISTRATION_B137_ADDENDUM11.md')


@functools.lru_cache(maxsize=1)
def execution_sources():
    result={}
    for p in [*HERE.glob('*.py'),*(HERE.parent/'elice_block').glob('*.py'),*(HERE.parent/'elice_exogenous').glob('*.py'),*[HERE.parent/n for n in REGS]]:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();old=O.subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==old.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


def choose(ctx,initial,segments,dev):
    family='TCN' if hasattr(initial,'blocks') else 'LSTM';path=G.WORK/'block_decision.json'
    if path.exists():
        saved=O.load(path);assert saved['execution_sources']==execution_sources();return saved
    prior=BASE_CHOOSE(ctx,initial,segments,dev)
    base_proof=ROOT/'data/.elice_block/probe1/result.json'
    proof=ROOT/'data/.elice_exogenous/probe1/result.json' if O.OUT.name=='.b137' else base_proof
    global_result=O.load(proof)['families'].get(family,{}) if proof.exists() else {}
    choice={'packed':prior,'block':{'all_pass':False,'use_packed':False,'reason':'Global family gate not met'},'execution_sources':execution_sources(),'B140_evidence_sha256':O.sha(base_proof),'workload_timing_evidence_sha256':O.sha(proof) if proof.exists() else None,'workload':'both_exogenous' if O.OUT.name=='.b137' else 'mixed_feedback'}
    if prior.get('use_packed') and global_result.get('all_pass') and global_result.get('use_packed'):
        ns=dict(E.namespace);ns.update(block_transform=B.ops.transform,chunk_forward=B.ops.chunk_forward)
        try:
            code=B.source()
            if O.OUT.name=='.b137':
                old='timings = [run(fast, True, True, i)[3]';assert code.count(old)==1
                code=code.replace(old,'timings = [run(fast, False, True, i)[3]')
            exec(compile(code,'<registered per-unit causal block qualifier>','exec'),ns)
            G.PACKED_QUALIFIED={};choice['block']=ns['qualify'](ctx,initial,segments,dev,G)
        except (AssertionError,RuntimeError) as exc:
            if type(exc).__name__=='OutOfMemoryError':raise
            choice['block']={'all_pass':False,'use_packed':False,'reason':str(exc)}
    O.save(path,choice);return choice


def compile_native(source,filename,mode,*args,**kwargs):
    if filename=='<Elice frozen native math, checkpoint resource hook>':
        O.save(G.WORK/'execution.json',{'base_payload_sources':G.sources(),'execution_sources':execution_sources(),'B140_evidence_sha256':O.sha(ROOT/'data/.elice_block/probe1/result.json'),'scope':'Future native worker, block only after per-unit gates; unchanged AdamW'})
        packed=P.P.transform(source);blocked=B.ops.transform(packed)
        forms={'original':source,'packed':packed,'block':blocked}
        source='\n'.join(code.replace('def native(','def _'+name+'_native(',1) for name,code in forms.items())+'''
def native(ctx,unit,family,initial,dev):
    proof=choose_packed(ctx,initial,ctx.prepared['train']['D10'],dev)
    selected=_block_native if proof['block'].get('use_packed') else _packed_native if proof['packed'].get('use_packed') else _original_native
    return selected(ctx,unit,family,initial,dev)
'''
        O.save(G.WORK/'block_derivation.json',{'execution_sources':execution_sources(),'forms_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in forms.items()},'derived_sha256':hashlib.sha256(source.encode()).hexdigest()})
    return P.ORIGINAL_COMPILE(source,filename,mode,*args,**kwargs)


if __name__=='__main__':
    execution_sources();P.choose=choose;P.compile_native=compile_native;O.chunk_forward=B.ops.chunk_forward
    original_save=R.save
    def save(path,value):
        if Path(path).name=='resource.json':value={**value,'cache':E.K.metrics(),'execution_sources':execution_sources()}
        return original_save(path,value)
    R.save=save
    binary=O.binary
    def checkpoint(path,value):
        if Path(path).name=='batch_resume.pt':value={**value,'execution_sources':execution_sources()}
        return binary(path,value)
    O.binary=checkpoint
    restore=G.restore_gpu
    def checked_restore(folder,*args,**kwargs):
        p=folder/'batch_resume.pt'
        if p.exists():assert O.torch.load(p,map_location='cpu',weights_only=False)['execution_sources']==execution_sources()
        return restore(folder,*args,**kwargs)
    G.restore_gpu=checked_restore
    original_write=Path.write_bytes;baseline=(ROOT/'data/.b135/fits').resolve()
    def immutable(path,data):
        resolved=Path(path).resolve()
        if resolved.is_relative_to(baseline):
            assert resolved.is_file() and O.sha(resolved)==hashlib.sha256(data).hexdigest();return len(data)
        return original_write(path,data)
    Path.write_bytes=immutable
    path=HERE.parent/'elice_exclusive/native_entry.py'
    try:exec(P.ORIGINAL_COMPILE(path.read_text(),'<exclusive cached qualified-block worker>','exec'),{'__name__':'__main__','__file__':str(Path(__file__))})
    finally:Path.write_bytes=original_write
