"""Check compact entrypoints, immutable archive bytes and audited paper sources."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,shutil,subprocess

ROOT=Path(__file__).resolve().parents[1]
sha=lambda b:hashlib.sha256(b).hexdigest()


def searchable_files(backend):
    if backend=='auto':backend='rg' if shutil.which('rg') else 'git'
    if backend=='rg':return subprocess.check_output(['rg','--files'],cwd=ROOT,text=True).splitlines(),'rg'
    # Git's wildmatch engine can validate .rgignore even on a server without rg.
    # --exclude-* does not remove tracked files, so subtract their ignored set.
    options=['--exclude-standard','--exclude-from=.rgignore']
    all_files=subprocess.check_output(['git','ls-files','--cached','--others',*options],cwd=ROOT,text=True).splitlines()
    ignored=set(subprocess.check_output(['git','ls-files','--cached','--ignored',*options],cwd=ROOT,text=True).splitlines())
    return [p for p in all_files if p not in ignored],'git-wildmatch (.rgignore validation)'


def main(backend='auto'):
    manifest=json.loads((ROOT/'archive/research_history/archive_manifest.json').read_text(encoding='utf8'))
    archived={}
    for item in manifest['files']:
        p=ROOT/item['archive_path'];raw=p.read_bytes()
        assert p.resolve().is_relative_to((ROOT/'archive').resolve())
        assert sha(raw)==item['sha256'] and len(raw)==item['bytes'],item['archive_path']
        original=subprocess.check_output(['git','show',manifest['origin_commit']+':'+item['original_path']],cwd=ROOT)
        assert raw==original,'Archive is not exact committed snapshot: '+item['original_path']
        archived[item['original_path']]=item
    caps={'AGENTS.md':8000,'CLAUDE.md':1800,'README.md':9500,'HANDOVER.md':4000,'PAPER_DESIGN.md':4500,'PROJECT_KNOWLEDGE.md':3500,'THESIS_RESULTS.md':1500,'ces_prediction/experiments/README.md':2600}
    for rel,cap in caps.items():assert (ROOT/rel).stat().st_size<=cap,'Default context grew: '+rel
    spec=importlib.util.spec_from_file_location('paper_source_audit',ROOT/'paper/build_results.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for stem,check in [('b136_enhance','b136_checks'),('b147_rtstyle','b147_checks'),('b144_epicl','b144_checks')]:module.audited(stem,check)
    summary=json.loads((ROOT/'paper/summary.json').read_text(encoding='utf8'))
    assert summary['EpICL_status']=='AUDITED' and not summary['new_fit_prediction_scoring_or_bootstrap']
    assert set(summary['results'])==set(module.UNITS)
    default,backend=searchable_files(backend)
    normalized=[s.replace('\\','/') for s in default]
    assert 'paper/RESULTS.md' in normalized and not any(s.startswith(('archive/','data/','docs/')) for s in normalized),'Default search exposes history'
    assert (ROOT/'ces_prediction/experiments/PREREGISTRATION_B147.md').is_file()
    assert 'paper/README.md' in (ROOT/'AGENTS.md').read_text(encoding='utf8')
    for rel in ['README.md','paper/README.md','paper/RESULTS.md','paper/METHODS.md','paper/NEXT.md','paper/SOURCES.md']:
        import re
        for target in re.findall(r'\]\(([^)]+)\)',(ROOT/rel).read_text(encoding='utf8')):
            if '://' in target or target.startswith('#'):continue
            path=(ROOT/rel).parent/target.split('#')[0]
            # Private figures are intentionally absent in clean clones.
            if '/data/' in path.resolve().as_posix():continue
            assert path.exists(),f'{rel} -> {target}'
    old_default=['AGENTS.md','CLAUDE.md','README.md','HANDOVER.md','PAPER_DESIGN.md','PROJECT_KNOWLEDGE.md','ces_prediction/experiments/README.md']
    current=['AGENTS.md','CLAUDE.md','README.md','paper/README.md','paper/RESULTS.md','paper/NEXT.md']
    before=sum(archived[r]['bytes'] for r in old_default);after=sum((ROOT/r).stat().st_size for r in current)
    print(json.dumps({'all_pass':True,'archive_snapshots_verified':len(archived),'audited_reports':3,'default_search_history_excluded':True,'search_filter_backend':backend,'old_required_document_bytes':before,'current_default_document_bytes':after,'document_byte_reduction_percent':100*(1-after/before),'note':'UTF-8 file bytes, not a tokenizer/context measurement; user unstaged README row included if present'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--search-backend',choices=('auto','rg','git'),default='auto')
    main(parser.parse_args().search_backend)
