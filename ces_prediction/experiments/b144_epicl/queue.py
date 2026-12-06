"""Fresh EpICL queue; original stopped attempt remains immutable."""
from pathlib import Path
import inspect,importlib.util,traceback,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('frozen_epicl_queue',HERE.parent/'b138_epicl/queue.py');Q=importlib.util.module_from_spec(spec);spec.loader.exec_module(Q)
Q.OUT=ROOT/'data/.b144';Q.HERE=HERE
code=inspect.getsource(Q.main);assert 'data/.b137/publication.json' in code and 'data/.elice_throughput/status.json' in code
code=code.replace('data/.b137/publication.json','data/.b143/publication.json').replace('data/.elice_throughput/status.json','data/.b143/status.json').replace('b138_','b144_')
exec(compile(code,'<same EpICL queue with repaired prerequisite and fresh output identity>','exec'),vars(Q))
if __name__=='__main__':
    try:Q.main()
    except BaseException as e:
        Q.OUT.mkdir(exist_ok=True);Q.status('failed',error=str(e),traceback=traceback.format_exc(),remaining_designs='NOT RUN');raise
