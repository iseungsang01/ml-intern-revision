"""Fix discarded-probe artifact hashing and install immutable RAM/GPU caches."""
from pathlib import Path
import inspect
import io
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'elice_full'))
import packed_entry as P
import cache as K

G=P.G;O=G.O
K.BASE_LABELS=O.labels;K.BASE_PACK=P.P.pack
O.labels=K.labels;P.P.pack=K.pack

# Preserve the frozen qualifier; hash actual discarded tensors in memory instead
# of referring to a nonexistent scientific-fit ZERO.pt at its final save call.
source=inspect.getsource(P.Q.qualify)
marker='captured, outputs, gradients = {}, [], []'
assert source.count(marker)==1
source=source.replace(marker,marker+';filehashes={}')
marker="                captured.update(copy.deepcopy(value))"
assert source.count(marker)==1
source=source.replace(marker,marker+"\n            elif path.suffix=='.pt':\n                buffer=io.BytesIO();O.torch.save(value,buffer);filehashes[path.as_posix()]=O.hashlib.sha256(buffer.getvalue()).hexdigest()")
marker='binary=binary, save=lambda *a, **kw: None, progress=lambda *a, **kw: None,'
assert source.count(marker)==1
source=source.replace(marker,marker+' sha=lambda path:filehashes[Path(path).as_posix()],')
namespace=dict(vars(P.Q));namespace['io']=io
exec(compile(source,'<discarded real-state RAM hashes and cached qualification>','exec'),namespace)
P.Q.qualify=namespace['qualify']

if __name__=='__main__':
    # The exclusive supervisor and its resource controls are unchanged. Its
    # __file__ points here so every owned child installs the same cache adapter.
    path=HERE.parent/'elice_exclusive/native_entry.py'
    original_save=P.R.save
    def save(path,value):
        if Path(path).name=='resource.json':value={**value,'cache':K.metrics()}
        return original_save(path,value)
    P.R.save=save
    original_write=Path.write_bytes
    baseline=(O.ROOT/'data/.b135/fits').resolve()
    def immutable_baseline(path,data):
        resolved=Path(path).resolve()
        if resolved.is_relative_to(baseline):
            # Both families share the audited baseline. Verify existing raw
            # bridge bytes, without transient truncation during peer reads.
            assert resolved.is_file() and O.sha(resolved)==O.hashlib.sha256(data).hexdigest()
            return len(data)
        return original_write(path,data)
    Path.write_bytes=immutable_baseline
    try:exec(compile(path.read_text(),'<exclusive worker with cached input adapter>','exec'),{'__name__':'__main__','__file__':str(Path(__file__))})
    finally:Path.write_bytes=original_write
