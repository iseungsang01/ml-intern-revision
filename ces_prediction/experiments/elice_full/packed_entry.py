"""Shared-MIG native entry with actual-TRAIN-qualified GPU input/feedback packing."""
from pathlib import Path
import argparse
import builtins
import hashlib
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'elice_gpu'))
import remote as R
sys.path.insert(0,str(HERE.parent/'gpu_transition'))
import runtime_gpu as G
sys.path.insert(0,str(HERE.parent/'gpu_packed'))
import packed as P
import resume_packed as Q

G.PACKED_BASE_GPU_SOURCE=G.gpu_source
G.PACKED_QUALIFIED={}
ORIGINAL_COMPILE=builtins.compile


def choose(ctx,initial,segments,dev):
    family='TCN' if hasattr(initial,'blocks') else 'LSTM'
    key=(ctx.prepared['artifact_sha256'],family)
    if key in G.PACKED_QUALIFIED:return G.PACKED_QUALIFIED[key]
    try:return Q.qualify(ctx,initial,segments,dev,G)
    except (AssertionError,RuntimeError) as exc:
        if type(exc).__name__=='OutOfMemoryError':raise
        result={'all_pass':False,'use_packed':False,'reason':str(exc)}
        G.O.save(G.WORK/('packed_rejected_'+family+'.json'),result)
        G.PACKED_QUALIFIED[key]=result;return result


def compile_native(source,filename,mode,*args,**kwargs):
    if filename=='<Elice frozen native math, checkpoint resource hook>':
        original=source
        candidate=P.transform(source)
        source=(original.replace('def native(','def _original_native(',1)+'\n'+
                candidate.replace('def native(','def _packed_native(',1)+'''
def native(ctx,unit,family,initial,dev):
    proof=choose_packed(ctx,initial,ctx.prepared['train']['D10'],dev)
    selected=_packed_native if proof['use_packed'] else _original_native
    return selected(ctx,unit,family,initial,dev)
''')
        G.O.save(G.WORK/'packed_derivation.json',{
            'original_native_sha256':hashlib.sha256(original.encode()).hexdigest(),
            'derived_native_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'scope':'GPU packing only after numeric equivalence and 5percent speed gate; same saved batch/optimizer schedule'})
    return ORIGINAL_COMPILE(source,filename,mode,*args,**kwargs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--supervisor',type=Path);p.add_argument('--worker',type=Path);a=p.parse_args()
    R.__file__=str(Path(__file__))  # Supervisor's exact owned child uses this entry.
    if a.supervisor:raise SystemExit(R.supervisor(a.supervisor.resolve()))
    G.O.pack=P.pack;G.O.choose_packed=choose
    builtins.compile=compile_native
    try:R.worker(a.worker.resolve())
    except Exception as exc:
        if type(exc).__name__=='OutOfMemoryError':raise SystemExit(75)
        raise
    finally:builtins.compile=ORIGINAL_COMPILE
