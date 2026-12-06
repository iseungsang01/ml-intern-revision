"""Same registered EpICL exports, with audited B143 as residual producer."""
from pathlib import Path
import sys,importlib.util,inspect,subprocess,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('frozen_epicl_export',HERE.parent/'b138_epicl/export.py');E=importlib.util.module_from_spec(spec);spec.loader.exec_module(E)
O=E.O;OUT=ROOT/'data/.b144';E.OUT=OUT
code=inspect.getsource(E.sources);assert "('b135','b136','b137')" in code
exec(compile(code.replace("('b135','b136','b137')","('b135','b136','b143')"),'<valid repaired producer source ancestry>','exec'),vars(E));BASE_SOURCES=E.sources


def sources():
    result=BASE_SOURCES()
    for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B144.md']:
        rel=p.relative_to(ROOT).as_posix();raw=p.read_bytes();head=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert raw.replace(b'\r\n',b'\n')==head.replace(b'\r\n',b'\n');result[rel]=O.sha(p)
    return result


E.sources=sources
code=inspect.getsource(E.main);assert 'b137' in code
exec(compile(code.replace('b137','b143'),'<same EpICL exports with valid repaired producer>','exec'),vars(E))


if __name__=='__main__':
    for k in list(os.environ):
        if k.startswith('CES_'):del os.environ[k]
    os.environ.update(O.PINS);O.torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):E.main()
