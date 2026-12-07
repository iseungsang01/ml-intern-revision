"""Vector method diagrams; metadata only, no observations or fitted outputs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
FIG=HERE/'figures'
PREVIEW=HERE.parents[1]/'data/current/manuscript/method_previews'
BLUE='#245477';TEAL='#167f85';INK='#243746';GRAY='#667683'


def box(ax,x,y,w,h,text,color=BLUE,face='#eef4f8',size=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008,rounding_size=.015',
                              edgecolor=color,facecolor=face,linewidth=1.3))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=INK,linespacing=1.45)


def arrow(ax,a,b,dashed=False,color=BLUE):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,
                               linewidth=1.2,color=color,linestyle='--' if dashed else '-'))


def save(fig,name):
    FIG.mkdir(exist_ok=True);PREVIEW.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.12)
    fig.savefig(PREVIEW/(name+'.png'),dpi=150,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def canvas(title):
    fig,ax=plt.subplots(figsize=(8.6,4.4));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ax.text(.01,.98,title,fontsize=15,fontweight='bold',color=INK,va='top')
    return fig,ax


def main():
    data=json.loads((HERE/'manuscript_provenance.json').read_text(encoding='utf8'))['generated_tokens']
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    for lang in ('en','ko'):
        ko=lang=='ko'
        if ko:
            font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
            plt.rcParams['font.family']=font_manager.FontProperties(fname='C:/Windows/Fonts/malgun.ttf').get_name()
        else:plt.rcParams['font.family']='DejaVu Sans'
        def tr(en,kr):return kr if ko else en

        fig,ax=canvas(tr('A. Training and causal inference','A. 학습과 인과적 추론'))
        ax.text(.01,.84,tr('OFFLINE TRAINING','방전 후 지도 학습'),color=TEAL,fontsize=10,fontweight='bold')
        box(ax,.025,.59,.25,.19,tr('TRAIN discharges\nBES / ECEI + CES labels','TRAIN 방전\nBES / ECEI + CES 정답'),TEAL)
        box(ax,.365,.59,.25,.19,tr('Fit normalization\nand model on TRAIN','TRAIN에서 정규화\n통계·모델 학습'),TEAL)
        box(ax,.705,.59,.265,.19,tr('Frozen model\nand TRAIN statistics','고정한 모델\n+ TRAIN 정규화 통계'),TEAL)
        arrow(ax,(.28,.685),(.36,.685),color=TEAL);arrow(ax,(.62,.685),(.7,.685),color=TEAL)
        ax.plot([.015,.985],[.49,.49],color='#c7d2da',lw=1)
        ax.text(.01,.445,tr('CAUSAL REPLAY / INFERENCE','인과적 재생 / 추론'),color=BLUE,fontsize=10,fontweight='bold')
        labels=[tr('Current / past\nBES + ECEI','현재·과거\nBES + ECEI'),tr('TRAIN-only\nnormalization','TRAIN 통계로\n정규화'),tr('Causal TCN\nsensor state','인과 TCN\n센서 시간 상태'),tr('Restore eV\nTi estimate','eV 단위 복원\nTi 추정값')]
        for x,label in zip((.025,.27,.515,.76),labels):box(ax,x,.19,.215,.19,label)
        for x in (.24,.485,.73):arrow(ax,(x,.285),(x+.025,.285))
        arrow(ax,(.835,.58),(.835,.40),True,color=TEAL)
        ax.text(.02,.06,tr('No current-shot CES input or temperature feedback. Reset only at original segment boundaries.',
                            '현재 방전 CES 입력·온도 되먹임 없음. 상태 초기화는 원래 연속 구간 경계에서만 수행.'),fontsize=9.1,color=GRAY)
        save(fig,'method_overview_'+lang)

        fig,ax=canvas(tr('B. Representative zero-CES TCN','B. 대표 무CES TCN 구조'))
        box(ax,.025,.61,.25,.19,tr('Fast sensors + clock\nCES slots fixed to zero','고속 센서 + 시간 정보\nCES 입력 슬롯은 0 고정'))
        box(ax,.365,.61,.25,.19,tr('Linear projection\n+ GELU','선형 특징 투영\n+ GELU'))
        box(ax,.705,.61,.265,.19,tr('Causal residual\nconvolution blocks','인과 잔차\n합성곱 블록'))
        arrow(ax,(.28,.705),(.36,.705));arrow(ax,(.62,.705),(.7,.705))
        ax.text(.835,.52,tr('Dilations: ','팽창률: ')+data['TCN_DILATIONS'],ha='center',fontsize=9.5,color=INK)
        box(ax,.705,.20,.265,.20,tr('LayerNorm + F MLP\nNormalized CES report','LayerNorm + F 출력층\n정규화된 CES 보고 온도'))
        arrow(ax,(.835,.60),(.835,.41))
        box(ax,.365,.20,.25,.20,tr('Member-specific\nTi scale + offset','해당 모델 TRAIN의\nTi 스케일·평균으로 복원'))
        box(ax,.025,.20,.25,.20,tr('Temperature in eV\nAbsolute-level output','온도 출력 (eV)\n절대 수준 추정'))
        arrow(ax,(.70,.30),(.62,.30));arrow(ax,(.36,.30),(.28,.30))
        ax.text(.02,.065,tr('Width ','블록 폭 ')+data['TCN_WIDTH']+tr('; kernel ','; 커널 ')+data['TCN_KERNEL']+
                tr('; receptive field ','; 수용장 ')+data['TCN_FIELD']+tr(' rows. Cached past activations, not predicted Ti, carry memory.',
                '행. 예측 온도 대신 과거 활성값 캐시가 시간 기억을 전달.'),fontsize=9.1,color=GRAY)
        save(fig,'tcn_architecture_'+lang)

        fig,ax=canvas(tr('C. Frozen V1-V4 ensemble: registered extension','C. 고정 V1–V4 앙상블: 등록된 확장 실험'))
        box(ax,.015,.39,.18,.22,tr('Same causal\nBES / ECEI\nstream','같은 인과적\nBES / ECEI\n입력 스트림'),size=10.5)
        for j,name in enumerate(('V1','V2','V3','V4')):
            y=.75-j*.18
            box(ax,.285,y,.285,.13,name+tr(' model\nOwn TRAIN normalization',' 모델\n자기 TRAIN 정규화'),size=10)
            box(ax,.645,y,.14,.13,tr('Restore\neV','eV 단위\n복원'),size=10)
            arrow(ax,(.20,.50),(.28,y+.065));arrow(ax,(.575,y+.065),(.64,y+.065));arrow(ax,(.79,y+.065),(.845,.50))
        box(ax,.85,.39,.135,.22,tr('Fixed\nequal\nmean','고정\n동일 가중\n평균'),color=TEAL,size=10.5)
        ax.text(.02,.07,tr('Evaluate on discharges excluded from every member TRAIN. Never average normalized temperatures.',
                            '모든 구성 모델의 TRAIN에서 제외된 방전에서 평가. 정규화된 온도를 직접 평균하지 않음.'),fontsize=9.1,color=GRAY)
        save(fig,'cross_design_ensemble_'+lang)
        fig,ax=canvas(tr('D. Four independent validation experiments','D. 서로 다른 네 검증 실험'))
        for j,name in enumerate(('V1','V2','V3','V4')):
            y=.73-j*.17
            box(ax,.02,y,.29,.12,name+tr(': own TRAIN set',': 해당 TRAIN 집합'),size=10.5)
            box(ax,.40,y,.20,.12,tr('Fit model ','모델 학습 ')+name,size=10.5)
            box(ax,.70,y,.28,.12,tr('Own VAL / TEST','해당 VAL / TEST'),color=TEAL,size=10.5)
            arrow(ax,(.315,y+.06),(.395,y+.06));arrow(ax,(.605,y+.06),(.695,y+.06))
        ax.text(.02,.10,tr('Each row has its own split. Membership can overlap across rows.',
                            '행마다 분할이 다르며, 서로 다른 행 사이에는 방전 소속이 겹칠 수 있음.'),fontsize=10,color=GRAY)
        ax.text(.02,.035,tr('For the combined ensemble, exclude the union of all member TRAIN sets before scoring.',
                            '앙상블 채점에는 모든 구성 모델 TRAIN의 합집합을 제외한 공통 방전을 사용.'),fontsize=9.5,color=GRAY)
        save(fig,'validation_protocol_'+lang)
    print('Generated eight bilingual vector method diagrams; no observed data used')


if __name__=='__main__':main()
