"""Original independent EpICL statistics with repaired batch provenance."""
from pathlib import Path
import sys,inspect,importlib.util
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE));import export as E
spec=importlib.util.spec_from_file_location('frozen_epicl_verify',HERE.parent/'b138_epicl/verify.py');V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
code=inspect.getsource(V.main)
assert 'b138' in code and "'B138'" in code
exec(compile(code.replace('b138','b144').replace("'B138'","'B144'"),'<same independently checked EpICL statistics, fresh identity>','exec'),vars(V))
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):V.main()
