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
    caps={'AGENTS.md':8000,'CLAUDE.md':1800,'README.md':9500,'docs/paper/admin/HANDOVER.md':4000,'docs/paper/admin/PAPER_DESIGN.md':4500,'docs/paper/admin/PROJECT_KNOWLEDGE.md':3500,'docs/paper/admin/THESIS_RESULTS.md':1700,'ces_prediction/experiments/README.md':2600}
    for rel,cap in caps.items():assert (ROOT/rel).stat().st_size<=cap,'Default context grew: '+rel
    spec=importlib.util.spec_from_file_location('paper_source_audit',ROOT/'docs/paper/build_results.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for stem,check in [('b136_enhance','b136_checks'),('b147_rtstyle','b147_checks'),('b144_epicl','b144_checks')]:module.audited(stem,check)
    layout=json.loads((ROOT/'archive/layout_manifest.json').read_text(encoding='utf8'))
    indexed={}
    for entry in subprocess.check_output(['git','ls-files','--stage','-z'],cwd=ROOT).split(b'\0'):
        if not entry:continue
        fields,path=entry.split(b'\t',1);indexed[path.decode('utf8')]=fields.split()[1].decode()
    immutable_moves=0
    for item in layout['files']:
        if item['new'].startswith(('archive/','docs/paper/evidence/','docs/paper/references/','docs/paper/data/')):
            assert indexed.get(item['new'])==item['git_blob'],'Moved committed content changed: '+item['new']
            immutable_moves+=1
    for rel in layout['current_frozen_source_paths']:
        assert (ROOT/rel).is_file(),'Current frozen source was moved: '+rel
    for stem,check in [('b136_enhance','b136_checks'),('b147_rtstyle','b147_checks'),('b144_epicl','b144_checks')]:
        report,_=module.audited(stem,check)
        for rel,h in report['sources'].items():
            raw=(ROOT/rel).read_bytes();lf=raw.replace(b'\r\n',b'\n')
            assert h in {sha(raw),sha(lf),sha(lf.replace(b'\n',b'\r\n'))},'Frozen source changed: '+rel
    summary=json.loads((ROOT/'docs/paper/summary.json').read_text(encoding='utf8'))
    assert summary['EpICL_status']=='AUDITED' and not summary['new_fit_prediction_scoring_or_bootstrap']
    assert set(summary['results'])==set(module.UNITS)
    default,backend=searchable_files(backend)
    normalized=[s.replace('\\','/') for s in default]
    assert 'docs/paper/RESULTS.md' in normalized and not any(s.startswith(('archive/','data/','docs/paper/evidence/','docs/paper/references/')) for s in normalized),'Default search exposes history/raw reports'
    assert (ROOT/'ces_prediction/experiments/PREREGISTRATION_B147.md').is_file()
    assert 'docs/paper/README.md' in (ROOT/'AGENTS.md').read_text(encoding='utf8')
    for rel in ['README.md','docs/paper/README.md','docs/paper/RESULTS.md','docs/paper/METHODS.md','docs/paper/NEXT.md','docs/paper/SOURCES.md']:
        import re
        for target in re.findall(r'\]\(([^)]+)\)',(ROOT/rel).read_text(encoding='utf8')):
            if '://' in target or target.startswith('#'):continue
            path=(ROOT/rel).parent/target.split('#')[0]
            # Private figures are intentionally absent in clean clones.
            if '/data/' in path.resolve().as_posix():continue
            if '/docs/paper/pdf/' in path.resolve().as_posix() and path.suffix=='.pdf':continue
            assert path.exists(),f'{rel} -> {target}'
    old_default=['AGENTS.md','CLAUDE.md','README.md','HANDOVER.md','PAPER_DESIGN.md','PROJECT_KNOWLEDGE.md','ces_prediction/experiments/README.md']
    current=['AGENTS.md','CLAUDE.md','README.md','docs/paper/README.md','docs/paper/RESULTS.md','docs/paper/NEXT.md']
    before=sum(archived[r]['bytes'] for r in old_default);after=sum((ROOT/r).stat().st_size for r in current)
    print(json.dumps({'all_pass':True,'archive_snapshots_verified':len(archived),'audited_reports':3,'current_frozen_sources_unchanged':len(layout['current_frozen_source_paths']),'physical_tracked_moves':len(layout['files']),'immutable_moved_git_blobs_verified':immutable_moves,'default_search_history_excluded':True,'search_filter_backend':backend,'old_required_document_bytes':before,'current_default_document_bytes':after,'document_byte_reduction_percent':100*(1-after/before),'note':'UTF-8 file bytes, not a tokenizer/context measurement; user unstaged README row included if present'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--search-backend',choices=('auto','rg','git'),default='auto')
    main(parser.parse_args().search_backend)
