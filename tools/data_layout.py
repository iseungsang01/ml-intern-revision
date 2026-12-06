"""Organize local real data by atomic moves; verify identities and selected SHA256.

Nothing under data is uploaded. No fitting, prediction or label transformation.
"""
from pathlib import Path
import argparse,base64,contextlib,hashlib,json,os,stat,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data';MANIFEST=DATA/'layout_manifest.json'
GROUPS={'raw','current','archive','literature','splits','maintenance','transfer'}
CURRENT={'.b73','.b75','.b78','.b105','.b116','.b117_focused','.b119','.b131','.b132','.b133','.b134','.b135','.b136','.b143','.b144','.b147'}
WORK=DATA/'maintenance/migrations/data_layout_20261207'


def load(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def identity(p):
    s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
def bounded(p):
    assert p.resolve().is_relative_to(DATA.resolve()),'Path outside local data workspace'
    return p


def destination(p):
    n=p.name
    if n in GROUPS or n in {'README.md','layout_manifest.json'}:return None
    if p.is_file():
        if p.suffix.lower()=='.csv':return 'raw/ces/'+n
        if n.endswith(('.bundle','.tar.gz','.zip')):return 'transfer/'+n
        if p.suffix.lower() in {'.py','.bat','.ps1'}:return 'maintenance/scripts/'+n
        if p.suffix.lower() in {'.log','.err','.out'}:return 'archive/logs/'+n
        return 'archive/summaries/'+n
    if n in {'nbi','raw_mus','mast'}:return {'nbi':'raw/nbi','raw_mus':'raw/fast_diagnostics','mast':'raw/external/mast'}[n]
    if n in {'scans','shot_papers'}:return 'literature/supplementary/'+n
    if n=='.b146':return 'current/figures'
    if n=='.b143_readout':return 'current/readouts/b143'
    if n.startswith('.realtime_literature'):return 'current/literature_checks/'+n.lstrip('.')
    if n in CURRENT:return 'current/runs/'+n.lstrip('.')
    if n in {'colab_b111','colab_b112'}:return 'current/support/'+n
    if n.startswith(('.physical_cleanup','.repo_reorg','.tool_cleanup')):return 'maintenance/migrations/'+n.lstrip('.')
    if n.startswith(('.elice','.gpu_','.gpu-')):return 'maintenance/runtime/'+n.lstrip('.')
    if 'cache' in n.lower():return 'archive/cache/'+n.lstrip('.')
    if n.startswith(('.fable','.claude','.lit','.nnces')):return 'archive/reviews/'+n.lstrip('.')
    return 'archive/runs/'+n.lstrip('.')


def files_under(p,links):
    if p.is_file():yield p;return
    for folder,dirs,files in os.walk(p,followlinks=False):
        for n in list(dirs):
            q=Path(folder)/n
            if q.is_symlink() or q.is_junction():
                target=bounded(q.resolve());assert target.is_dir(),'Missing nested directory target'
                links.append({'old':q.relative_to(DATA).as_posix(),'target_old':target.relative_to(DATA).as_posix(),'target_file_id':identity(target)[:2],'original_reference':os.readlink(q)});dirs.remove(n)
        for n in files:
            q=Path(folder)/n;assert not q.is_symlink(),'Unexpected file link; inspect before moving';yield q


def plan():
    assert not MANIFEST.exists(),'Already organized; use verify, never migrate twice'
    result=[]
    for p in sorted(DATA.iterdir(),key=lambda p:p.name):
        new=destination(p)
        if new is None:continue
        target=DATA/new;bounded(p);bounded(target);assert not target.exists(),new
        assert not p.is_symlink() and not p.is_junction()
        result.append({'old':p.name,'new':new,'kind':'directory' if p.is_dir() else 'file'})
    assert sum(x['new'].startswith('raw/ces/') for x in result)>0,'Real CES CSVs missing'
    assert len({v['new'] for v in result})==len(result),'Destination collision; inspect plan'
    return result


def remap(rel,ops):
    for op in ops:
        if rel==op['old'] or (op['kind']=='directory' and rel.startswith(op['old']+'/')):return op['new']+rel[len(op['old']):]
    return rel


def make_directory_links(pairs):
    if not pairs:return []
    if os.name!='nt':
        for old,target in pairs:old.symlink_to(target,target_is_directory=True)
        return [p for p,_ in pairs]
    code="$ErrorActionPreference='Stop'; $layoutRows=([Console]::In.ReadToEnd() | ConvertFrom-Json); foreach ($layoutRow in $layoutRows) { New-Item -ItemType Junction -Path $layoutRow.alias -Target $layoutRow.target -ErrorAction Stop | Out-Null; [Console]::Out.WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($layoutRow.alias))) }"
    result=subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',code],input=json.dumps([{'alias':str(p),'target':str(t)} for p,t in pairs]),text=True,capture_output=True)
    created=[Path(base64.b64decode(line,validate=True).decode('utf8')) for line in result.stdout.splitlines()]
    save(WORK/'last_link_creation.json',{'created':[str(p.relative_to(DATA)) for p in created],'returncode':result.returncode})
    assert result.returncode==0,'Directory link creation failed; inspect preserved receipts'
    return created


def apply(resume_preflight=False):
    ops=plan();WORK.mkdir(parents=True,exist_ok=True)
    lock=WORK/'started.json'
    if lock.exists():
        assert resume_preflight and not (WORK/'operations_completed.json').exists(),'Prior attempt: no blind retry'
        assert load(lock)['operations']==ops and not (WORK/'preflight_attempt1.json').exists()
        (WORK/'preflight_attempt1.json').write_bytes(lock.read_bytes())
    save(lock,{'started':time.time(),'operations':ops,'preflight_resume':resume_preflight});entries=[];hashed=0;links=[]
    for number,op in enumerate(ops):
        src=DATA/op['old']
        for p in files_under(src,links):
            rel=p.relative_to(src).as_posix() if src.is_dir() else ''
            check=op['new'].startswith('raw/ces/') or (op['new'].startswith('current/') and p.suffix.lower() in {'.pt','.npz','.joblib','.json','.png','.svg'})
            v={'old':p.relative_to(DATA).as_posix(),'new':op['new']+('/'+rel if rel else ''),'identity':identity(p)}
            if check:v['sha256']=digest(p);hashed+=1
            entries.append(v)
        if number%200==0:print('Inventory '+str(number)+'/'+str(len(ops))+' items',flush=True)
    save(WORK/'file_inventory.json',entries)
    for v in links:v['new']=remap(v['old'],ops);v['target_new']=remap(v['target_old'],ops)
    save(WORK/'nested_links.json',links)
    finished=[]
    for op in ops:
        src=bounded(DATA/op['old']);dst=bounded(DATA/op['new']);assert not dst.exists()
        dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst);finished.append(op)
        save(WORK/'operations_completed.json',finished)
    pairs=[]
    for i,v in enumerate(links):
        link=DATA/v['new'];target=bounded(DATA/v['target_new']);assert identity(target)[:2]==v['target_file_id']
        assert link.is_junction() or link.is_symlink()
        backup=WORK/'old_links'/str(i);assert backup.resolve().is_relative_to(DATA.resolve()) and not backup.exists()
        backup.parent.mkdir(parents=True,exist_ok=True);link.rename(backup);pairs.append((link,target))
    make_directory_links(pairs)
    save(MANIFEST,{'version':1,'scope':'Local filesystem organization only; numerical contents unchanged; server artifacts not implicitly downloaded/moved','operations':ops,'inventory':'maintenance/migrations/data_layout_20261207/file_inventory.json','nested_links':'maintenance/migrations/data_layout_20261207/nested_links.json','started':load(lock)['started'],'completed':time.time(),'groups':sorted(GROUPS),'local_files':len(entries),'sha256_files':hashed})
    verify(full=True)


def resolve_data(old):
    p=Path(old);assert not p.is_absolute() and '..' not in p.parts
    if not MANIFEST.exists():return DATA/p
    rel=p.as_posix()
    for op in load(MANIFEST)['operations']:
        if rel==op['old'] or (op['kind']=='directory' and rel.startswith(op['old']+'/')):return DATA/(op['new']+rel[len(op['old']):])
    return DATA/p


def verify(full=False):
    m=load(MANIFEST);entries=load(DATA/m['inventory']);hashed=0;parents=set();root=DATA.resolve()
    for v in entries:
        rel=Path(v['new']);assert not rel.is_absolute() and '..' not in rel.parts
        p=DATA/rel
        if p.parent not in parents:
            assert p.parent.resolve().is_relative_to(root);parents.add(p.parent)
        s=p.lstat();observed=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
        assert stat.S_ISREG(s.st_mode) and observed==v['identity'],v['new']
        if full and 'sha256' in v:assert digest(p)==v['sha256'],v['new'];hashed+=1
    links=load(DATA/m['nested_links'])
    for v in links:
        p=DATA/v['new'];target=bounded(DATA/v['target_new'])
        assert (p.is_junction() or p.is_symlink()) and p.resolve()==target.resolve() and identity(target)[:2]==v['target_file_id']
    loose=[p.name for p in DATA.iterdir() if p.name not in GROUPS|{'README.md','layout_manifest.json'}]
    assert not loose,'Unexpected old/loose data paths: '+str(loose[:10])
    report={'all_pass':True,'top_level_groups':len(GROUPS),'moved_items':len(m['operations']),'files_identity_verified':len(entries),'nested_directory_links_retargeted_verified':len(links),'sha256_verified_now':hashed,'recorded_sha256_files':m['sha256_files'],'raw_CSVs':sum(v['new'].startswith('raw/ces/') and v['new'].endswith('.csv') for v in entries)}
    save(WORK/'verification.json',report)
    save(WORK/'verification_history'/(str(time.time_ns())+'.json'),report)
    if full:save(WORK/'full_hash_verification.json',report)
    print(json.dumps(report))


@contextlib.contextmanager
def legacy_view(operations):
    """Temporary original data paths for an explicitly invoked legacy command."""
    made=[];lock=WORK/'legacy_view.lock'
    with lock.open('x',encoding='ascii') as f:f.write(str(os.getpid()))
    try:
        planned=[]
        for op in operations:
            old=DATA/op['old'];target=bounded(DATA/op['new']);assert target.exists() and not old.exists(),op['old']
            assert old.parent==DATA and target.resolve().is_relative_to(DATA.resolve())
            planned.append((old,target,target.is_dir()))
        save(WORK/'legacy_links.json',{'active':True,'planned':[p.name for p,_,_ in planned],'created':[]})
        if os.name=='nt':
            directories=[{'alias':str(p),'target':str(t)} for p,t,isdir in planned if isdir]
            if directories:
                code="$ErrorActionPreference='Stop'; $layoutRows=([Console]::In.ReadToEnd() | ConvertFrom-Json); foreach ($layoutRow in $layoutRows) { New-Item -ItemType Junction -Path $layoutRow.alias -Target $layoutRow.target -ErrorAction Stop | Out-Null; [Console]::Out.WriteLine([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($layoutRow.alias))) }"
                result=subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',code],input=json.dumps(directories),text=True,capture_output=True)
                targets={str(p):(p,t,isdir) for p,t,isdir in planned if isdir}
                for line in result.stdout.splitlines():
                    name=base64.b64decode(line,validate=True).decode('utf8');assert name in targets;made.append(targets[name])
                assert result.returncode==0,'Directory alias creation failed; created aliases are cleaned up'
        for old,target,isdir in planned:
            if isdir:
                if os.name=='nt':continue
                old.symlink_to(target,target_is_directory=True)
            else:os.link(target,old)
            made.append((old,target,isdir))
        save(WORK/'legacy_links.json',{'active':True,'created':[p.name for p,_,_ in made]})
        yield
    finally:
        for old,target,isdir in reversed(made):
            assert old.parent==DATA and target.resolve().is_relative_to(DATA.resolve())
            if isdir:
                assert (old.is_junction() or old.is_symlink()) and old.resolve()==target.resolve()
                if old.is_symlink():old.unlink()
                else:old.rmdir() # Junction only; never recursive and never the target.
            else:
                assert os.path.samefile(old,target);old.unlink() # Remove only our extra hardlink.
        save(WORK/'legacy_links.json',{'active':False,'created':[]})
        assert lock.read_text(encoding='ascii')==str(os.getpid());lock.unlink()


def smoke():
    m=load(MANIFEST);ops=m['operations'];chosen=[]
    for pred in [lambda v:v['new'].startswith('raw/ces/'),lambda v:v['old']=='.b146']:
        found=next((v for v in ops if pred(v)),None)
        if found:chosen.append(found)
    assert len(chosen)==2
    before={v['new']:identity(DATA/v['new']) for v in chosen}
    with legacy_view(chosen):
        for v in chosen:
            original=DATA/v['old'];canonical=DATA/v['new'];assert original.exists()
            if canonical.is_file():assert digest(original)==digest(canonical)
            else:assert original.resolve()==canonical.resolve()
    for v in chosen:
        assert not (DATA/v['old']).exists() and identity(DATA/v['new'])==before[v['new']]
    print('Actual CSV hardlink and existing figure-directory alias smoke PASS; target IDs unchanged, aliases cleaned, no model run')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('plan','apply','verify','smoke','run'));parser.add_argument('--full-hash',action='store_true');parser.add_argument('--resume-preflight',action='store_true');args,command=parser.parse_known_args()
    if args.action=='plan':
        p=plan();print(json.dumps({'items_to_move':len(p),'raw_csvs':sum(x['new'].startswith('raw/ces/') for x in p),'groups':sorted(GROUPS)}))
    elif args.action=='apply':apply(args.resume_preflight)
    elif args.action=='verify':verify(args.full_hash)
    elif args.action=='smoke':smoke()
    else:
        if command and command[0]=='--':command=command[1:]
        assert command,'Supply an explicitly authorized legacy Python script after --'
        with legacy_view(load(MANIFEST)['operations']):subprocess.run([sys.executable,*command],cwd=ROOT,check=True)


if __name__=='__main__':main()
