"""One registered scope-only repair of the original independent B130 verifier."""
import hashlib,json,pathlib,subprocess,sys
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'b130_activity_clock'))
import model130 as C
def main():
    C.env()
    files=[pathlib.Path(__file__).resolve(),HERE.parent/'PREREGISTRATION_B130_ADDENDUM1.md']
    provenance={}
    for p in files:
        rel=p.relative_to(ROOT).as_posix();blob=subprocess.check_output(['git','show','HEAD:'+rel],cwd=ROOT)
        assert p.read_bytes().replace(b'\r\n',b'\n')==blob.replace(b'\r\n',b'\n'),'Uncommitted verifier repair'
        provenance[rel]=C.sha(p)
    result=C.P.load_json(C.DOC);assert C.sources()==result['sources'],'Producer sources changed'
    before=C.sha(C.DOC)
    original=C.HERE/'verify130.py';source=original.read_text(encoding='utf8')
    replacements={
      "nb=A['nbr'][pj];nb=nb[nb>=0];q=int(R['gi'][r]);y=G['ti'][nb]":
        "neighbours=A['nbr'][pj];neighbours=neighbours[neighbours>=0];q=int(R['gi'][r]);y=G['ti'][neighbours]",
      "assert len(nb)<=16 and (nb<q).all() and np.all(G['seg'][nb]==G['seg'][q])":
        "assert len(neighbours)<=16 and (neighbours<q).all() and np.all(G['seg'][neighbours]==G['seg'][q])",
      "w=dense_w(t[nb],t[q],A['ls'][pj],A['noise'][pj])":
        "w=dense_w(t[neighbours],t[q],A['ls'][pj],A['noise'][pj])"}
    for a,b in replacements.items():assert source.count(a)==1;source=source.replace(a,b)
    assert not (C.OUT/'independent_audit.json').exists(),'Audit exists; no blind verification replay'
    namespace={'__name__':'registered_b130_verifier_fix','__file__':str(original)}
    exec(compile(source,str(original), 'exec'),namespace)
    namespace['main']()
    assert C.sha(C.DOC)==before and C.sources()==result['sources']
    for rel,h in provenance.items():assert C.sha(ROOT/rel)==h
    audit=C.P.load_json(C.OUT/'independent_audit.json')
    audit['registered_verification_adapter']={'sources':provenance,'original_verifier_sha256':C.sha(original),
        'substitutions':len(replacements),'arithmetic_or_tolerances_changed':False,'producer_unchanged':True}
    C.save(C.OUT/'independent_audit.json',audit)
    C.P.save_text(ROOT/'docs/paper/b130_checks.md','# B130 independent checks\n\n'+json.dumps(audit,indent=2)+'\n')
    print('B130 corrective independent replay passed; original producer unchanged',flush=True)
if __name__=='__main__':main()
