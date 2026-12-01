"""Frozen original fresh-fit loop with only the qualified observer backend."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,sys
import common_resume125 as R
C=R.C
sys.path.insert(0,str(R.HERE.parent/'b127_observer_runtime'))
from hybrid127 import HybridModel


def main():
    a=argparse.ArgumentParser();a.add_argument('--unit',required=True,choices=('V3_q3','V4a'))
    a.add_argument('--kind',required=True,choices=('observer_discrete','observer_continuous'));v=a.parse_args()
    assert (v.unit,v.kind)!=(R.UNIT,R.KIND),'Interrupted fit must use exact restoration adapter'
    _,operational=R.guard()
    assert not C.folder(v.unit,v.kind).exists(),'No fresh-fit retry'
    C.save(R.W/'backend_fits'/f'{v.unit}_{v.kind}.json',{'unit':v.unit,'kind':v.kind,'backend':'hybrid127','resumed':False,'sources':operational})
    source=(C.HERE/'train125.py').read_text(encoding='utf8')
    ns={'__name__':'b125_qualified_backend_fresh','__file__':str(C.HERE/'train125.py')}
    exec(compile(source,str(C.HERE/'train125.py'),'exec'),ns)
    ns['Model']=HybridModel
    ns['run'](v.unit,v.kind)


if __name__=='__main__':main()
