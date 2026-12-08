"""Registered execution repair without editing frozen scientific source."""
import hashlib,json
from pathlib import Path


def repaired_source(text):
    assert text.count('ii,nn,ww')==3
    return text.replace('ii,nn,ww','ii,cell_counts,ww')


if __name__=='__main__':
    original=Path(__file__).with_name('run163.py');root=original.parents[3]
    manifest=json.loads((root/'local_revalidation_manifest.json').read_text())
    rel=original.relative_to(root).as_posix()
    assert hashlib.sha256(original.read_bytes()).hexdigest()==manifest['sha256'][rel]
    namespace={'__file__':str(original),'__name__':'__main__'}
    exec(compile(repaired_source(original.read_text(encoding='utf8')),str(original),'exec'),namespace)
