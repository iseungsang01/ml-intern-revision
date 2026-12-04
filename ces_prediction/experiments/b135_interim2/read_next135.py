"""Second immutable author-requested snapshot of all saved predictions."""
from pathlib import Path
import sys,inspect,subprocess,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b135_interim'))
import read135 as R
original=inspect.getsource(R.run);derived=original
for a,b in [('PREREGISTRATION_B135_ADDENDUM1.md','PREREGISTRATION_B135_ADDENDUM5.md'),('b135_interim.json','b135_interim2.json'),('b135_interim_checks.json','b135_interim2_checks.json'),('b135_interim.md','b135_interim2.md')]:
    expected=2 if a=='b135_interim.json' else 1
    assert derived.count(a)==expected,(a,derived.count(a));derived=derived.replace(a,b)
out=ROOT/'data/.b135/interim2';assert not out.exists();out.mkdir(parents=True)
(out/'derivation.json').write_text(json.dumps({'source_sha256':R.C.sha(Path(R.__file__)),'function_sha256':hashlib.sha256(original.encode()).hexdigest(),'derived_sha256':hashlib.sha256(derived.encode()).hexdigest()}),encoding='utf8')
ns=dict(vars(R));ns.update(__file__=str(Path(__file__)),HERE=HERE,OUT=out)
exec(compile(derived,'<second immutable B135 interim snapshot>','exec'),ns)
if __name__=='__main__':ns['run']()
