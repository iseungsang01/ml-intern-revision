"""Author-authorized exclusive instance worker; same qualified training math."""
from pathlib import Path
import argparse
import builtins
import os
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'elice_full'))
import packed_entry as P
R=P.R;G=P.G


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--supervisor',type=Path);p.add_argument('--worker',type=Path);a=p.parse_args()
    stop=Path('/home/elicer/2026_cvpr/experiments/40_matched_shuffle/STOP')
    assert stop.exists(),'Exclusive author mode requires other experiment STOP flag'
    R.stage=lambda:'KSTAR_AUTHOR_EXCLUSIVE'
    R.__file__=str(Path(__file__))
    if a.supervisor:raise SystemExit(R.supervisor(a.supervisor.resolve()))
    original_fraction=G.O.torch.cuda.set_per_process_memory_fraction
    def fraction(value,device=None):return original_fraction(.45,device)
    G.O.torch.cuda.set_per_process_memory_fraction=fraction
    original_save=R.save
    def save(path,value):
        if Path(path)==G.O.OUT/'started.json' and set(value)=={'sources'}:
            # The controller already owns this receipt. Two independent workers
            # verify it instead of racing to rewrite one shared temp filename.
            assert G.O.load(Path(path))['sources']==value['sources']
            return
        if Path(path).name=='qualification_elice.json':
            value={**value,'allocator_cap_MiB':.45*G.O.torch.cuda.get_device_properties(0).total_memory/2**20,
                   'resource_mode':'Exclusive instance; at most two own native workers, one CPU thread each'}
        return original_save(path,value)
    R.save=save
    G.O.pack=P.P.pack;G.O.choose_packed=P.choose
    builtins.compile=P.compile_native
    try:R.worker(a.worker.resolve())
    except Exception as exc:
        if type(exc).__name__=='OutOfMemoryError':raise SystemExit(75)
        raise
    finally:builtins.compile=P.ORIGINAL_COMPILE
