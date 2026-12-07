"""Original diagrams of the locked B155 protocol; no outcome values."""
import hashlib,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import build_method_figures as V
import primary155 as P


def validation(tr,lang,m,c,s):
    fig,ax=V.canvas(4.5)
    fig.set_size_inches(7.4,4.15)
    V.panel(ax,.15,9.2,'a',tr('One chronological evaluation boundary','하나의 공통 시간순 평가 경계'))
    fraction=len(s['dev'])/(len(s['dev'])+len(s['test']));cut=1.2+13.6*fraction
    V.box(ax,1.2,7.7,cut-1.2,.8,tr('Development','개발 집합'),V.BLUE,V.BLUE_BG)
    V.box(ax,cut,7.7,14.8-cut,.8,tr('Chronological TEST','시간순 TEST'),V.TEAL,V.TEAL_BG,8.5)
    dev=m['development'];test=m['chronological_test']
    for x,cohort in (((1.2+cut)/2,dev),((cut+14.8)/2,test)):
        V.label(ax,x,8.83,str(cohort['clusters'])+tr(' groups | ','군집 | ')+str(cohort['files'])+tr(' shots with F','개 유효 방전'),8.5)
        V.label(ax,x,7.38,str(cohort['shot_min'])+'–'+str(cohort['shot_max']),8,V.MUTED)
    V.panel(ax,.15,6.85,'b',tr('Development-only model selection','개발 집합 내부의 모델 선택'))
    groups=s['dev'];cell=7.1/len(groups)
    for i,inner in enumerate(s['inner']):
        y=5.8-i*.9;val=set(inner['val'])
        V.label(ax,1.2,y+.21,tr('Fold ','분할 ')+str(i+1),8.5,ha='left')
        for j,g in enumerate(groups):
            color,face=(V.AMBER,V.AMBER_BG) if g in val else (V.BLUE,V.BLUE_BG)
            ax.add_patch(V.Rectangle((3.0+j*cell,y),cell-.015,.42,facecolor=face,edgecolor=color,lw=.35))
        V.arrow(ax,[(10.1,y+.21),(10.55,y+.21)],head=False)
    ax.plot([10.55,10.55],[4.21,6.01],color=V.INK,lw=.9)
    V.arrow(ax,[(10.55,5.1),(11.1,5.1)])
    V.box(ax,11.1,4.5,3.75,1.2,tr('Shared endpoint $E^*$','공통 종료점 $E^*$')+'\n'+', '.join(map(str,c['candidate_epochs'])),V.PURPLE,V.PURPLE_BG,9)
    V.label(ax,5.0,3.45,tr('Blue: inner TRAIN   |   Amber: inner VAL','파랑: 내부 TRAIN   |   주황: 내부 VAL'),8,V.MUTED)
    V.panel(ax,.15,2.7,'c',tr('Refit, freeze and evaluate','전체 개발 집합 재학습 → 고정 → 평가'))
    V.box(ax,1.1,.7,4.2,1.25,tr('All development groups\nSeeds refitted from scratch','개발 군집 전체\nseed별 무작위 초기화·재학습'),V.BLUE,V.BLUE_BG,8.8)
    V.box(ax,6.0,.7,3.5,1.25,tr('Freeze predictors\nEqual seed means','예측기 고정\nseed 동일 가중 평균'),V.PURPLE,V.PURPLE_BG,8.8)
    V.box(ax,10.2,.7,4.6,1.25,tr('Same later TEST rows\nfor every estimator','모든 모델에 동일한\n후기 TEST 채점 행'),V.TEAL,V.TEAL_BG,8.8)
    V.arrow(ax,[(5.3,1.325),(6,1.325)]);V.arrow(ax,[(9.5,1.325),(10.2,1.325)])
    V.save(fig,'primary_validation_'+lang)


def aggregation(tr,lang,c):
    fig,ax=V.canvas(2.8)
    V.panel(ax,.15,5.65,'a',tr('Fresh same-cohort seed ensembles','같은 개발 집합에서 새로 학습한 seed 앙상블'))
    V.tensor(ax,.4,2.0,.9,1.6)
    V.label(ax,.85,4.,'BES / ECEI',8.5,weight='bold')
    V.arrow(ax,[(1.3,2.8),(2,2.8)],head=False)
    ax.plot([2,2],[1.8,4.1],color=V.INK,lw=.9)
    for family,y in [('TCN',3.6),('Mixer',1.3)]:
        for off in (.12,.06,0):V.box(ax,3+off,y+off,3.5,1.05,color=V.PURPLE,face=V.PURPLE_BG)
        V.label(ax,4.75,y+.525,family+' × '+str(len(c['seeds'])),10)
        V.box(ax,7.4,y,3.25,1.05,tr('Restore eV\nEqual seed mean','eV 복원\nseed 동일 가중 평균'),V.TEAL,V.TEAL_BG,9)
        V.arrow(ax,[(2,y+.525),(3,y+.525)])
        V.arrow(ax,[(6.62,y+.525),(7.4,y+.525)])
        V.arrow(ax,[(10.65,y+.525),(11.3,y+.525)],head=False)
    ax.plot([11.3,11.3],[1.825,4.125],color=V.INK,lw=.9)
    V.arrow(ax,[(11.3,2.975),(12,2.975)])
    V.box(ax,12,2.2,3.35,1.55,tr('Fixed half mean','고정 절반 평균'),V.AMBER,V.AMBER_BG,9.5)
    V.label(ax,7.2,.45,tr('Common development statistics; no learned gate','같은 개발 집합 통계 사용 · 학습 게이트 없음'),8,V.MUTED)
    V.save(fig,'primary_aggregation_'+lang)


def main():
    m,c,d=P.protocol();private=P.ROOT/'data/current/b155_validation/split.json'
    assert private.is_file() and hashlib.sha256(private.read_bytes()).hexdigest()==m['split_sha256']
    s=json.loads(private.read_text(encoding='utf8'))
    dims={'ACTIVE_INPUT_WIDTH':str(d['input']),'TCN_WIDTH':str(d['width']),
          'TCN_BLOCKS':str(len(d['dilations'])),'TCN_KERNEL':str(d['kernel']),
          'TCN_FIELD':str(c['context_rows'])}
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    plt.rcParams.update({'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.unicode_minus':False})
    for lang in ('en','ko'):
        plt.rcParams['font.family']='Malgun Gothic' if lang=='ko' else 'DejaVu Sans'
        def tr(en,ko):
            if en=='Pack input\n+ clock':return '입력 구성\n시간·패딩' if lang=='ko' else 'Pack input\nclock / mask'
            if en=='TRAIN mean\nfill + z-score':return 'TRAIN 평균\n대치·z-score' if lang=='ko' else en
            if en=='first three blocks shown':return '처음 세 블록의 연결 예시' if lang=='ko' else 'initial three blocks shown'
            return ko if lang=='ko' else en
        V.overview(tr,'primary_'+lang,dims)
        V.architecture(tr,'primary_'+lang,dims)
        validation(tr,lang,m,c,s);aggregation(tr,lang,c)
    receipt={'scope':'Locked primary methods, no predictions or outcomes',
             'scientific_commit':m['scientific_commit'],'split_sha256':m['split_sha256'],
             'registered_model_sources':{p.relative_to(P.ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in P.PACKAGE.glob('*.py')}}
    (P.HERE/'figures/primary_provenance.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print('Generated primary protocol, architecture and aggregation figures')


if __name__=='__main__':main()
