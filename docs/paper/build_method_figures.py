"""Original vector figures of frozen code; reference artwork is not reused.
Visual grammar: Bai et al. Fig.1 https://vladlen.info/papers/TCN.pdf ;
Chen et al. Fig.1 https://arxiv.org/pdf/2303.06053 ;
Nie et al. Fig.1 https://arxiv.org/pdf/2211.14730 .
Our one-convolution pre-norm block follows models90.py, not Bai's block.
"""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FIG=HERE/'figures'
PREVIEW=ROOT/'data/current/manuscript/method_previews'
MEMBERSHIPS=ROOT/'data/maintenance/diagram_references_20261207/split_memberships.json'
INK,MUTED,LINE='#263442','#657586','#9ba8b5'
BLUE,BLUE_BG='#3976a6','#e6f0f8'
PURPLE,PURPLE_BG='#7966a8','#eee9f7'
AMBER,AMBER_BG='#b88332','#faf0dc'
TEAL,TEAL_BG='#298b82','#e1f2ed'
ROSE,ROSE_BG='#b8687e','#fae9ee'

def label(ax,x,y,text,size=9,color=INK,ha='center',weight='normal',**kw):
    return ax.text(x,y,text,fontsize=size,color=color,ha=ha,va='center',fontweight=weight,linespacing=1.3,**kw)

def box(ax,x,y,w,h,text='',color=BLUE,face=BLUE_BG,size=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.07',edgecolor=color,facecolor=face,linewidth=.9))
    if text: label(ax,x+w/2,y+h/2,text,size)

def arrow(ax,points,color=INK,dashed=False,head=True):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=.9,linestyle='--' if dashed else '-')
    a,b=points[-2:]
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>' if head else '-',mutation_scale=8,linewidth=.9,color=color,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0))

def panel(ax,x,y,letter,title):
    label(ax,x,y,'('+letter+')',10,ha='left',weight='bold')
    label(ax,x+.66,y,title,9.5,ha='left',weight='bold')

def tensor(ax,x,y,w,h,rows=7,cols=5):
    # Uniform cells encode axes only, never fabricated sensor amplitudes.
    ax.add_patch(Rectangle((x,y),w,h,facecolor=BLUE_BG,edgecolor=BLUE,linewidth=.8))
    for i in range(1,cols): ax.plot([x+w*i/cols]*2,[y,y+h],color='white',lw=.7)
    for i in range(1,rows): ax.plot([x,x+w],[y+h*i/rows]*2,color='white',lw=.7)
    ax.add_patch(Rectangle((x,y),w,h/rows,facecolor=BLUE,edgecolor='none',alpha=.8))

def canvas(height):
    fig=plt.figure(figsize=(7.4,height));ax=fig.add_axes([.015,.02,.97,.96])
    ax.set(xlim=(0,16),ylim=(0,height/7.4*16));ax.axis('off')
    return fig,ax

def save(fig,name):
    FIG.mkdir(exist_ok=True);PREVIEW.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(PREVIEW/(name+'.png'),dpi=180);plt.close(fig)

def overview(tr,lang,d):
    fig,ax=canvas(3.35)
    panel(ax,.15,6.9,'a',tr('Causal sensor-to-temperature mapping','인과적 센서–온도 추정'))
    tensor(ax,.35,3.25,1.1,1.9,cols=6)
    label(ax,.9,5.48,'BES / ECEI',9,weight='bold')
    label(ax,.11,4.2,tr('time','시간'),8,rotation=90)
    label(ax,.9,2.93,r'$X_{\leq k}$',10)
    box(ax,2,3.55,1.7,1.3,tr('TRAIN mean\nfill + z-score','TRAIN 평균 대치\n+ z-score'),size=7.5)
    box(ax,4.15,3.55,1.65,1.3,tr('Pack input\n+ clock','입력 구성\n+ 시간 간격'))
    label(ax,4.97,3.2,r'$L\times '+d['ACTIVE_INPUT_WIDTH']+'$',8.5)
    box(ax,6.25,3.55,1.6,1.3,'Linear\n+ GELU',AMBER,AMBER_BG)
    for off in (.12,.06,0): box(ax,8.38+off,3.55+off,2.05,1.3,color=PURPLE,face=PURPLE_BG)
    label(ax,9.4,4.23,'Causal TCN\n'+r'$\times\,'+d['TCN_BLOCKS']+'$',9)
    label(ax,9.4,3.2,r'$H\in\mathbb{R}^{L\times '+d['TCN_WIDTH']+'}$',8.5)
    box(ax,10.98,3.55,1.7,1.3,'LN +\nF head',AMBER,AMBER_BG)
    box(ax,13.15,3.55,1.7,1.3,tr('Restore\nscale','온도 단위\n복원'),TEAL,TEAL_BG)
    for left,right in ((1.45,2),(3.7,4.15),(5.8,6.25),(7.85,8.38),(10.55,10.98),(12.68,13.15)):
        arrow(ax,[(left,4.2),(right,4.2)])
    arrow(ax,[(14.85,4.2),(15.65,4.2)])
    label(ax,15.35,4.65,r'$\widehat T_{i,k}$',11);label(ax,15.35,3.83,'eV',8.5,TEAL)
    label(ax,7.05,3.2,r'$L\times '+d['TCN_WIDTH']+'$',8.5)
    box(ax,4.1,5.7,6.35,.6,tr('Available inputs: BES / ECEI + intersample clock','가용 입력: BES / ECEI + 표본 간격'),LINE,'#f5f7f9',8.3)
    arrow(ax,[(4.97,5.7),(4.97,4.85)],LINE,True)
    panel(ax,.15,1.93,'b',tr('TRAIN-only supervision','TRAIN 전용 지도 신호'))
    box(ax,4.15,.45,2.5,.78,tr('CES target','CES 표적'),ROSE,ROSE_BG)
    box(ax,7.2,.45,2.1,.78,r'$(F_k-\mu_T)/\sigma_T$',ROSE,ROSE_BG)
    box(ax,10.35,.45,2.85,.78,tr('Masked MSE','유효 표적 MSE'),ROSE,ROSE_BG)
    arrow(ax,[(6.65,.84),(7.2,.84)],ROSE);arrow(ax,[(9.3,.84),(10.35,.84)],ROSE)
    arrow(ax,[(12.9,4.2),(12.9,2.35),(11.78,2.35),(11.78,1.23)],ROSE,True)
    label(ax,12.6,2.6,r'$\widehat f_k$',10,ROSE)
    label(ax,14.25,2.95,r'$\mu_T+\sigma_T\widehat f_k$',9,TEAL)
    save(fig,'method_overview_'+lang)

def architecture(tr,lang,d):
    fig,ax=canvas(4.15)
    panel(ax,.15,8.57,'a',tr('Dilated causal context','팽창 인과 합성곱의 시간 문맥'))
    xs=np.linspace(.9,7.2,15);ys=[2.8,4.1,5.4,6.7]
    active=[{14}]
    for dilation in (4,2,1):
        active.append({i-q*dilation for i in active[-1] for q in range(3) if i-q*dilation>=0})
    active=active[::-1]
    for ell,dilation in enumerate((1,2,4)):
        for dst in range(15):
            for q in range(3):
                src=dst-q*dilation
                if src<0: continue
                highlight=dst in active[ell+1]
                ax.plot([xs[src],xs[dst]],[ys[ell],ys[ell+1]],color=BLUE if highlight else '#e4e9ee',lw=.75 if highlight else .45,zorder=1,alpha=.6 if highlight else .8)
        label(ax,.2,(ys[ell]+ys[ell+1])/2,r'$d='+str(dilation)+'$',8,ha='left')
    for ell,y in enumerate(ys):
        for i,x in enumerate(xs): ax.add_patch(Circle((x,y),.065,color=BLUE if i in active[ell] else '#cfd9e2',zorder=3))
    ax.plot([7.43,7.43],[2.65,7.0],color=LINE,lw=.8,linestyle='--')
    label(ax,7.73,4.75,tr('future','미래'),8,MUTED,rotation=90)
    label(ax,.9,2.35,r'$k-14$',8);label(ax,4.05,2.35,r'$\cdots$',11);label(ax,7.2,2.35,r'$k$',9,weight='bold')
    label(ax,4,7.15,tr('first three blocks shown','처음 세 블록의 연결 예시'),8,MUTED)
    box(ax,.9,.45,6.3,.9,tr('Full encoder: ','전체 인코더: ')+d['TCN_BLOCKS']+tr(' blocks | context ','개 블록 | 문맥 ')+d['TCN_FIELD']+tr(' rows','행'),PURPLE,PURPLE_BG,8.8)
    panel(ax,8.3,8.57,'b',tr('Implemented residual block','실제 구현한 잔차 블록'))
    x,w=10.05,3.05;label(ax,11.575,7.9,r'$h_{\ell-1,k}$',10)
    entries=[(6.8,'LayerNorm + GELU',BLUE,BLUE_BG),(5.27,'Causal Conv1D\n'+r'$K='+d['TCN_KERNEL']+r',\ d_\ell$',PURPLE,PURPLE_BG),(3.92,'GELU',AMBER,AMBER_BG),(2.7,'Dropout',AMBER,AMBER_BG)]
    last_y=7.65
    for y,text,color,face in entries:
        h=.86 if 'Conv' in text else .64
        box(ax,x,y,w,h,text,color,face,8.5);arrow(ax,[(11.575,last_y),(11.575,y+h)]);last_y=y
    ax.add_patch(Circle((11.575,1.64),.2,facecolor='white',edgecolor=INK,lw=1));label(ax,11.575,1.65,'+',12)
    arrow(ax,[(11.575,2.7),(11.575,1.84)])
    arrow(ax,[(11.575,7.6),(14.75,7.6),(14.75,1.64),(11.775,1.64)])
    label(ax,15.02,4.8,'identity',8,MUTED,rotation=90)
    arrow(ax,[(11.575,1.44),(11.575,.85)]);label(ax,11.575,.48,r'$h_{\ell,k}$',10)
    box(ax,8.35,5.55,1.3,.7,tr(r'past $z_\ell$',r'과거 $z_\ell$'),TEAL,TEAL_BG,8)
    arrow(ax,[(9.65,5.9),(10.05,5.9)],TEAL)
    arrow(ax,[(11.575,6.8),(11.575,6.5),(9,6.5),(9,6.25)],TEAL,True)
    label(ax,8.98,5.13,r'$2d_\ell$ '+tr('rows','행'),8,TEAL)
    label(ax,11.78,6.48,r'$z_{\ell,k}$',8,BLUE,ha='left')
    save(fig,'tcn_architecture_'+lang)

def validation(tr,lang,metadata):
    fig,ax=canvas(3.45);panel(ax,.15,7.1,'a',tr('Frozen discharge assignments','고정된 방전 배정'))
    fig.set_size_inches(7.4,2.95)
    units=('V1_r2_k0','V2_s1_k0','V3_q3','V4a');manifests=metadata['manifests']
    all_ids=sorted({i for m in manifests.values() for s in ('train','val','test') for i in m[s]})
    cols={idx:j for j,idx in enumerate(all_ids)};matrix=np.zeros((4,len(all_ids)),dtype=int)
    descriptions=[('V1','Random discharge','무작위 방전'),('V2','Discharge cluster','방전 군집'),('V3','Rolling origin','Rolling origin'),('V4','Later block','후반 시간 블록')]
    colors=['#eef1f4',BLUE,'#e0ba6d',TEAL]
    for row,unit in enumerate(units):
        m=manifests[unit];subsets=[set(m[s]) for s in ('train','val','test')]
        assert not any(a&b for j,a in enumerate(subsets) for b in subsets[j+1:])
        for code,split in enumerate(('train','val','test'),1):
            for idx in m[split]: matrix[row,cols[idx]]=code
        y=5.8-row*.9
        # Run-length rectangles keep the assignment strips vector at print size.
        edges=np.r_[0,np.flatnonzero(np.diff(matrix[row]))+1,len(all_ids)]
        for start,end in zip(edges[:-1],edges[1:]):
            ax.add_patch(Rectangle((3.7+8.1*start/len(all_ids),y),
                         8.1*(end-start)/len(all_ids),.46,
                         facecolor=colors[matrix[row,start]],edgecolor='none'))
        name,en,ko=descriptions[row];label(ax,.25,y+.23,name,10,ha='left',weight='bold');label(ax,1.05,y+.23,tr(en,ko),8.5,ha='left')
        label(ax,13.68,y+.23,' / '.join(str(len(m[s])) for s in ('train','val','test')),8.5)
    label(ax,7.75,6.62,tr('Archive-file order (same columns in every row)','자료 파일 순서 (모든 행에서 같은 열)'),8.5)
    label(ax,13.68,6.62,'TRAIN / VAL / TEST',8)
    for x,text,color in ((3.7,'TRAIN',BLUE),(5.8,'VAL','#e0ba6d'),(7.6,'TEST',TEAL),(9.5,tr('unused','미배정'),'#eef1f4')):
        ax.add_patch(Rectangle((x,2.52),.28,.2,facecolor=color,edgecolor=LINE,lw=.4));label(ax,x+.4,2.62,text,8,ha='left')
    panel(ax,.15,1.9,'b',tr('One fitted estimator per design','각 설계에서 독립된 추정기 학습'))
    for x,text,color,face in ((1.1,'TRAIN',BLUE,BLUE_BG),(4.55,tr(r'Fit $\theta_m$',r'$\theta_m$ 학습'),PURPLE,PURPLE_BG),(8,tr('Internal VAL','내부 VAL'),AMBER,AMBER_BG),(11.45,tr('Reported scores','현재 보고 점수'),TEAL,TEAL_BG)):
        box(ax,x,.48,2.6,.78,text,color,face)
    for left in (3.7,7.15,10.6): arrow(ax,[(left,.87),(left+.85,.87)])
    save(fig,'validation_protocol_'+lang)

def ensemble(tr,lang):
    fig,ax=canvas(3.6);panel(ax,.15,7.4,'a',tr('Frozen cross-design experts','고정된 교차 설계 전문가'))
    tensor(ax,.45,3.25,.95,1.65,cols=4);label(ax,.93,5.35,'BES / ECEI',8.5,weight='bold');label(ax,.93,2.85,r'$X_{\leq k}$',10)
    arrow(ax,[(1.4,4.05),(2.05,4.05)],head=False);ax.plot([2.05,2.05],[1.65,6.45],color=INK,lw=.9)
    for j in range(4):
        y=6.05-j*1.6;m=str(j+1);label(ax,2.65,y+.38,'V'+m,9,weight='bold')
        box(ax,3.25,y,2.3,.8,r'$(X-\mu_x^{('+m+r')})/\sigma_x^{('+m+r')}$',BLUE,BLUE_BG,9)
        box(ax,6.2,y,2.25,.8,'TCN '+r'$\theta_'+m+'$',PURPLE,PURPLE_BG,9)
        box(ax,9.1,y,2.65,.8,r'$\mu_T^{('+m+r')}+\sigma_T^{('+m+r')}\widehat f^{('+m+r')}_k$',TEAL,TEAL_BG,9)
        arrow(ax,[(2.05,y+.4),(2.25,y+.4)]);arrow(ax,[(2.98,y+.4),(3.25,y+.4)])
        arrow(ax,[(5.55,y+.4),(6.2,y+.4)]);arrow(ax,[(8.45,y+.4),(9.1,y+.4)]);arrow(ax,[(11.75,y+.4),(12.4,y+.4)],head=False)
    ax.plot([12.4,12.4],[1.65,6.45],color=INK,lw=.9);arrow(ax,[(12.4,4.05),(13,4.05)])
    box(ax,13,3.15,2.45,1.8,color=TEAL,face=TEAL_BG)
    label(ax,14.23,4.55,tr('Equal mean','동일 가중 평균'),8.5)
    label(ax,14.23,3.72,r'$\frac{1}{|\mathcal{M}|}\sum_m\widehat T^{(m)}_{i,k}$',10)
    label(ax,14.23,2.85,tr('Temperature (eV)','온도 (eV)'),9,TEAL)
    label(ax,4.4,7.05,tr('Own TRAIN statistics','각 TRAIN 통계'),8,MUTED)
    label(ax,7.32,7.05,tr('Frozen weights','고정 가중치'),8,MUTED)
    label(ax,10.42,7.05,tr('Restore absolute eV','절대 온도 eV 복원'),8,MUTED)
    save(fig,'cross_design_ensemble_'+lang)

def main():
    dims=json.loads((HERE/'manuscript_provenance.json').read_text(encoding='utf8'))['generated_tokens']
    if not MEMBERSHIPS.is_file(): raise FileNotFoundError('Frozen identifier-only split snapshot required: '+str(MEMBERSHIPS))
    metadata=json.loads(MEMBERSHIPS.read_text(encoding='utf8'))
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.unicode_minus':False})
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    for lang in ('en','ko'):
        plt.rcParams['font.family']='Malgun Gothic' if lang=='ko' else 'DejaVu Sans'
        def tr(en,ko): return ko if lang=='ko' else en
        overview(tr,lang,dims);architecture(tr,lang,dims);validation(tr,lang,metadata);ensemble(tr,lang)
    (FIG/'provenance.json').write_text(json.dumps({
        'split_snapshot_sha256':hashlib.sha256(MEMBERSHIPS.read_bytes()).hexdigest(),
        'frozen_manifest_sha256':metadata['sha256'],
        'model_source_sha256':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'ces_prediction/experiments/b105_merit/model105.py',ROOT/'ces_prediction/experiments/b90_methods/models90.py')},
        'visual_references':[{'url':u,'figure':'1','artwork_reused':False} for u in
            ('https://vladlen.info/papers/TCN.pdf','https://arxiv.org/pdf/2303.06053','https://arxiv.org/pdf/2211.14730')],
        'tensor_cells':'Axis schematic; no simulated values',
        'membership_cells':'Actual frozen assignment; anonymized archive-file order',
        'active_input_view':'Nonzero feature subspace; reserved zero columns are omitted graphically',
        'reported_partition':'Reused internal VAL; TEST assignment is shown but is not scored here',
        'reference_artwork_reused':False},indent=2)+'\n',encoding='utf8')
    print('Generated eight bilingual vector diagrams; no fits or predictions')

if __name__=='__main__': main()
