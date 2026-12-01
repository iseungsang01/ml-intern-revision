"""Generate source-backed records and push only audited B134 outputs."""
import common134 as C
import subprocess,re
def main():
    audit=C.load(C.OUT/'audit.json');report=C.load(C.OUT/'readout.json');assert audit['all_pass'] and audit['report_sha256']==C.sha(C.OUT/'readout.json')
    bases=C.load(C.OUT/'workflow/publication_bases.json')
    for rel,h in bases.items():assert C.sha(C.ROOT/rel)==h,'Concurrent record change '+rel
    assert not subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT).strip(),'Foreign staged work'
    lines=['## 4.93 B134: matched ordinary-history and recursive-exposure learning','',report['scope'],'',
        'Source: docs/paper/b134_overnight.json/md; audit b134_checks.json. The table fixes free3000/F/all, GPfast recursive-trained versus observed-trained, both evaluated with own feedback.',
        '', '| Design | MSE change % | 95% interval | Excludes zero |','|---|---:|---|---|']
    for unit in C.UNITS:
        r=report['results'][unit+'|free3000|F|all']
        if r['status']!='EVALUATED':lines.append('| '+unit+' | NOT READ | - | - |');continue
        v=r['contrasts']['GPfast_trained_aware|aware_vs_GPfast_trained_observed|aware']
        lines.append(f"| {unit} | {v['MSE_change_percent']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['excludes_zero']} |")
    lines+=['','All families, direct-observation references, TRAIN-selected mixture, scenarios, targets and pointwise intervals are retained in the complete report. No automatic replacement or deployment claim. Subsequent registered longer/further-initialization training on independently obtained data could overturn the fixed-budget findings.','']
    section='\n'.join(lines);path=C.ROOT/'docs/paper/b134_overnight.md';path.write_text(path.read_text(encoding='utf8')+'\n'+section,encoding='utf8')
    path=C.ROOT/'PROJECT_KNOWLEDGE.md';text=path.read_text(encoding='utf8');m=re.search(r'^## 5[.\s]',text,re.M)
    text=text[:m.start()]+section+'\n'+text[m.start():] if m else text+'\n'+section;path.write_text(text,encoding='utf8')
    for rel,entry in [('THESIS_RESULTS.md',section),('PAPER_DESIGN.md','B134: matched native LSTM/TCN continuation and GP residual-tree refits under observed versus own-feedback exposure, TRAIN-only closed-loop blend selection. All four designs, reused VAL, no new TEST or formal stability/latency claim. Results b134_overnight.json/md; checks b134_checks.json.')]:
        path=C.ROOT/rel;path.write_text(path.read_text(encoding='utf8')+'\n\n'+entry+'\n',encoding='utf8')
    path=C.ROOT/'HANDOVER.md';path.write_text('B134 COMPLETE / audited: matched GP+fast/LSTM/TCN history-exposure learning and TRAIN-selected closed-loop blend. See docs/paper/b134_overnight.json/md,b134_checks.json. B125/B128 unchanged.\n\n'+path.read_text(encoding='utf8'),encoding='utf8')
    path=C.ROOT/'ces_prediction/check_records.py';text=path.read_text(encoding='utf8');assert '"docs/paper/b134_overnight.md"' not in text
    path.write_text(text.replace('SOURCES = (','SOURCES = (\n    "docs/paper/b134_overnight.md",',1),encoding='utf8')
    for command in (['py','-m','pytest','-q'],['py','ces_prediction/check_records.py']):subprocess.run(command,cwd=C.ROOT,check=True)
    paths=['docs/paper/b134_overnight.json','docs/paper/b134_overnight.md','docs/paper/b134_checks.json','PROJECT_KNOWLEDGE.md','PAPER_DESIGN.md','THESIS_RESULTS.md','HANDOVER.md','ces_prediction/check_records.py']
    subprocess.run(['git','add','--',*paths],cwd=C.ROOT,check=True)
    assert sorted(subprocess.check_output(['git','diff','--cached','--name-only'],cwd=C.ROOT,text=True).splitlines())==sorted(paths)
    subprocess.run(['git','commit','-m','Publish audited overnight recursive exposure learning'],cwd=C.ROOT,check=True);subprocess.run(['git','push','origin','HEAD'],cwd=C.ROOT,check=True)
    C.save(C.OUT/'publication.json',{'complete':True,'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=C.ROOT,text=True).strip(),'report_sha256':C.sha(C.ROOT/'docs/paper/b134_overnight.json')})
if __name__=='__main__':main()
