"""A1 verified prepared-statistics loader; original numerical functions retained."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'b154_cross_design'))
import run154 as R


def install(commit):
    original=R.sources

    def receipt(value):
        out=original(value)
        for p in [*HERE.glob('*.py'),HERE.parent/'PREREGISTRATION_B154_A1_PREPARED.md']:
            rel=p.relative_to(R.ROOT).as_posix()
            old=subprocess.check_output(['git','show',value+':'+rel],cwd=R.ROOT)
            assert old.replace(b'\r\n',b'\n')==p.read_bytes().replace(b'\r\n',b'\n')
            out[rel]=R.sha(p)
        return out

    def prepared_loader(unit,device):
        import common105
        prepared=R.O.D.data116.load_prepared(unit)
        stats=prepared['identity']['stats'];manifest=prepared['identity']['manifest']
        prov=R.O.load(R.ROOT/'data/.b105/provenance.json')['prepared'][unit]
        assert common105.digest(stats)==prov['stats_hash']
        assert common105.digest(manifest)==prov['manifest_hash']
        folder=R.ROOT/'data/.b94/confirm'/(unit+'__1701__TX')
        assert manifest==R.O.load(folder/'manifest.json')
        assert set(stats['train_files'])==set(manifest['train'])
        p=R.ROOT/'data/.b136/fits'/unit/'TCN/ZERO.pt'
        done=R.O.load(p.parent/'complete.json');assert R.sha(p)==done['files']['ZERO.pt']
        model=R.O.D.model105.AnchorTCN().eval()
        model.load_state_dict(R.torch.load(p,map_location='cpu',weights_only=True))
        identity={'checkpoint_sha256':R.sha(p),'manifest_sha256':R.sha(folder/'manifest.json'),
                  'normalization_sha256':hashlib.sha256(json.dumps(stats,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                  'normalization_source':'Original B105 prepared.identity.stats',
                  'prepared_sha256':prepared['artifact_sha256']}
        return stats,manifest,model.to(device),identity

    R.sources=receipt;R.stats_and_model=prepared_loader
    # Only redirect the verifier entry point; all inference/statistics stay original.
    source=inspect.getsource(R.main)
    needle="str(HERE/'verify154.py')"
    assert source.count(needle)==1
    derived=source.replace(needle,'str(Path('+repr(str(HERE/'verify154_a1.py'))+'))')
    namespace=vars(R)
    exec(compile(derived,'<B154 A1 verifier entry redirect>','exec'),namespace)
    return {'original_main_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'derived_main_sha256':hashlib.sha256(derived.encode()).hexdigest(),
            'only_source_derivation':'Verifier entry redirected to A1 normalization qualification'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    derivation=install(a.commit)
    if not a.preflight:R.save(R.OUT/'A1_derivation.json',derivation)
    try:R.main(a.commit,a.preflight)
    except Exception as exc:
        if not a.preflight:R.state('failed',error_type=type(exc).__name__,error=str(exc))
        raise
