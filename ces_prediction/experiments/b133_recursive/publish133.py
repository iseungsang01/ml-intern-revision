"""Publish only audited outputs and generated records, preserving unrelated work."""
import common133 as C
import subprocess,re

def main():
    audit=C.load(C.OUT/'audit.json');assert audit['all_pass'] and audit['report_sha256']==C.sha(C.OUT/'readout.json')
    begun=C.load(C.OUT/'workflow/started.json')
    for rel,h in begun['publication_bases'].items():assert C.sha(C.ROOT/rel)==h,'Concurrent record edit '+rel
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT).strip(),'Foreign staged work'
    report=C.load(C.OUT/'readout.json');lines=['## 4.92 B133: frozen recursive operation','',report['scope'],'',
        'Four validation designs reported; no model fit or new TEST. Sources: docs/paper/b133_recursive.json/md and b133_checks.md.',
        'The following fixed contrast is LSTM feedback versus GPfast feedback, F, free3000/all; negative is smaller MSE.',
        '', '| Design | MSE change % | 95% interval | Excludes zero |','|---|---:|---|---|']
    for unit in C.UNITS:
        r=report['results'][unit+'|free3000|F|all']
        if r['status']!='EVALUATED':lines.append('| '+unit+' | NOT READ | - | - |');continue
        v=r['contrasts']['LSTM|feedback_vs_GPfast|feedback']
        lines.append(f"| {unit} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['','All scenarios, targets, policies, hybrids, exceptions and intervals remain in the report. No automatic model replacement, physical-truth, full-family, equality or formal stability claim. Fixed-fit intervals omit selection and refit uncertainty. Negative results can be challenged by a separately registered TRAIN-only rollout-trained candidate on the same causal support.','']
    section='\n'.join(lines)
    path=C.ROOT/'docs/paper/b133_recursive.md';path.write_text(path.read_text(encoding='utf8')+'\n'+section,encoding='utf8')
    path=C.ROOT/'PROJECT_KNOWLEDGE.md';text=path.read_text(encoding='utf8');m=re.search(r'^## 5[.\s]',text,re.M)
    text=text[:m.start()]+section+'\n'+text[m.start():] if m else text+'\n'+section;path.write_text(text,encoding='utf8')
    for rel,entry in [('THESIS_RESULTS.md',section),('PAPER_DESIGN.md','B133: frozen GP+fast/LSTM/TCN ordinary causal replay and own-output recursive operation; actual/pseudo source tracking, recovery and fixed causal hybrids; all four designs, exploratory reused VAL, no TEST or fits. Results b133_recursive.json/md; independent scope b133_checks.md.')]:
        path=C.ROOT/rel;path.write_text(path.read_text(encoding='utf8')+'\n\n'+entry+'\n',encoding='utf8')
    path=C.ROOT/'HANDOVER.md';path.write_text('B133 COMPLETE / independently checked within b133_checks.md scope. Frozen ordinary and recursive GP+fast/LSTM/TCN, source-aware/purge policies and own-output hybrids; four designs, no new fits/TEST. Results docs/paper/b133_recursive.json/md. No automatic B125/B128 resume.\n\n'+path.read_text(encoding='utf8'),encoding='utf8')
    path=C.ROOT/'ces_prediction/check_records.py';text=path.read_text(encoding='utf8')
    assert '"docs/paper/b133_recursive.md"' not in text
    path.write_text(text.replace('SOURCES = (','SOURCES = (\n    "docs/paper/b133_recursive.md",',1),encoding='utf8')
    for command in (['py','-m','pytest','-q'],['py','ces_prediction/check_records.py']):subprocess.run(command,cwd=C.ROOT,check=True)
    paths=['docs/paper/b133_recursive.json','docs/paper/b133_recursive.md','docs/paper/b133_checks.md','PROJECT_KNOWLEDGE.md','THESIS_RESULTS.md','PAPER_DESIGN.md','HANDOVER.md','ces_prediction/check_records.py']
    subprocess.run(['git','add','--',*paths],cwd=C.ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT,text=True).splitlines();assert sorted(staged)==sorted(paths)
    subprocess.run(['git','commit','-m','Publish audited ordinary and recursive multimodel operation'],cwd=C.ROOT,check=True)
    subprocess.run(['git','push','origin','HEAD'],cwd=C.ROOT,check=True)
    C.save(C.OUT/'publication.json',{'complete':True,'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=C.ROOT,text=True).strip(),'report_sha256':C.sha(C.ROOT/'docs/paper/b133_recursive.json')})
if __name__=='__main__':main()
