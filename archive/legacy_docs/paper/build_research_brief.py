"""Build a self-contained Korean research brief from existing audited aggregate JSONs only."""
from pathlib import Path
import json,hashlib,html,datetime,time,ctypes,os
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'research_brief_current.html';MANIFEST=HERE/'research_brief_sources.json';INPUTS={}

METHOD_EXPLANATION='''
<section id="validation"><h2>V1–V4: 무엇을 분리해 검증하는가</h2>
<p>네 설계는 모델 네 종류가 아니라 <b>학습·평가 방전을 나누는 네 방식</b>이다. 같은 방전 안의 행을 무작위로 섞어 학습·평가하지 않는다. 어느 설계도 주 설계로 지정하지 않는다.</p>
<div class="scroll"><table><thead><tr><th>설계</th><th>원래 외부 평가의 분리 방식</th><th>답하려는 질문과 한계</th><th>현재 저장 모델의 단위</th></tr></thead><tbody>
<tr><th>V1 · 방전 무작위 분할</th><td>방전을 다섯 fold로 나누고 한 fold를 평가한다. 원 설계는 재분할 r2–r4를 사용한다.</td><td>같은 캠페인 분포에서 다른 방전에 적용되는가? 서로 가까운 방전이 양쪽에 있을 수 있어 캠페인 미래 전이와는 다르다.</td><td><code>V1_r2_k0</code></td></tr>
<tr><th>V2 · shot 군집 차단</th><td>이어진 shot 번호 차가 3 이하인 방전들을 군집으로 묶고, 군집 전체를 같은 fold에 배치한다. 원 설계는 세 배정의 5-fold다.</td><td>서로 유사할 수 있는 인접 방전을 외부 학습·평가에 나누지 않아도 성립하는가? 군집은 시간·운전 유사성의 대리 규칙이다.</td><td><code>V2_s1_k0</code></td></tr>
<tr><th>V3 · rolling origin</th><td>방전을 shot 순 다섯 구간으로 나누고, 앞 구간들로 학습해 바로 다음 구간을 평가한다. 학습 범위를 넓히며 반복한다.</td><td>이전 캠페인 이력으로 이후 구간에 일반화되는가? 각 단계의 학습 방전 수와 운전 분포가 함께 달라진다.</td><td><code>V3_q3</code>: 원 외부 설계의 앞 세 구간 fit / 넷째 구간 평가 단위</td></tr>
<tr><th>V4 · 고정 시간순 분할</th><td>V4a는 shot 31991까지 fit, 32312부터 외부 평가한다. 원 설계의 V4b는 fit 상한을 32310으로 바꾼 민감도 대조다.</td><td>캠페인 앞부분에서 만든 모델을 후반부에 적용할 수 있는가? 분포 이동과 학습 규모의 영향을 구분해 해석해야 한다.</td><td><code>V4a</code>; 현재 추가 비교에 V4b는 포함되지 않음</td></tr>
</tbody></table></div>
<div class="note"><b>현재 HTML의 숫자는 원 설계 전체의 외부 TEST 성적이 아니다.</b> B133 추가 비교는 위 네 저장 단위의 <b>내부 VAL</b>에서 한 저장 fit씩 채점했다. 원 외부 fit 방전에서 약 15%를 VAL로 분리하며, V1/V2는 방전 무작위, V3/V4는 뒤쪽 방전을 사용한다. 따라서 현재 V2 내부 VAL까지 군집이 완전히 차단됐다고 하거나, 현재 V4 열을 shot 32312 이후 외부 TEST 성적으로 읽으면 안 된다. 전체 fold·재분할·초기화의 변동도 현재 구간에 포함되지 않는다.</div>
<p class="source">원 설계: PAPER_DESIGN.md §7, b73_targets/designs.py. 현재 TRAIN/VAL/TEST 정의: b85_unified/common85.py의 make_val_split, data85.py의 unit_manifest; 저장 단위: b105_merit/common105.py. 현재 결과는 재사용 VAL 탐색이며 새 미오염 검증이 아니다.</p></section>

<section id="gp-logic"><h2>현재 GP + gradient boosting의 실제 로직</h2>
<p>현재 비교 기준은 <b>7조건 공유 GP+fast / 실제 CES 이력만</b>이다. 국소 GP를 먼저 계산하고, TRAIN에서 학습해 고정한 HGB 잔차 모델을 더한다. GP 공분산과 트리를 공동 최적화하는 GPBoost와는 다르다.</p>
<div class="flow"><b>허용된 실제 CES 수신</b><span>→</span><b>최근 최대 16개로 국소 GP</b><span>→</span><b>현재까지의 특징 구성</b><span>→</span><b>고정 잔차 HGB 보정</b><span>→</span><b>현재 출력</b></div>
<h3>1. 입력과 허용 이력</h3><p>현재 query 시각을 q, CES 가용 규칙을 r이라 한다. 같은 방전·연속 구간에서 r이 허용하고 q보다 이른 실제 CES 중 최근 최대 16개를 H(q) = {(tᵢ, yᵢ)}로 선택한다. 현재 채점 CES와 미래 CES는 입력에서 제외한다. 장비 결측·held·상한 제외값은 유효 관측으로 넣지 않는다.</p>
<p>‘실제 CES 이력만’에서는 결측 중에도 출력은 매 시점 만들지만 추정값을 H(q)에 넣지 않는다. 마지막 실제 관측 시각을 a라 하면 관측 나이는 age(q) = q − a로 계속 증가한다. CES가 복귀하면 허용되는 시점부터 새 실제 값을 사용한다.</p>
<h3>2. GP의 평균: 관측 산술평균과 예측 평균은 다르다</h3>
<div class="formula">n = |H(q)| ≤ 16<br>ȳ = (1/n) Σᵢ yᵢ &nbsp;;&nbsp; sᵧ² = (1/n) Σᵢ (yᵢ − ȳ)² &nbsp;;&nbsp; zᵢ = (yᵢ − ȳ)/sᵧ</div>
<p>ȳ는 허용 관측의 단순 산술평균이고, sᵧ는 같은 관측들로 구한 표준편차다. 코드의 분산 분모는 n이다. 이를 사용해 국소 목표값을 표준화한다.</p>
<div class="formula">kℓ(t,t′) = (1 + √3 |t − t′|/ℓ) exp(−√3 |t − t′|/ℓ)<br>A = Kℓ + (η + ε)I &nbsp;;&nbsp; [Kℓ]ᵢⱼ = kℓ(tᵢ,tⱼ) &nbsp;;&nbsp; [kq]ᵢ = kℓ(q,tᵢ)<br><b>μGP(q) = ȳ + sᵧ kqᵀ A⁻¹ z</b><br>동일한 식: μGP(q) = ȳ + Σᵢ wᵢ(q)(yᵢ − ȳ), &nbsp; w(q) = A⁻¹kq</div>
<p>커널은 Matérn 3/2다. wᵢ는 단순 평균의 동일 가중치가 아니며, 합이 1이거나 각 가중치가 양수일 필요도 없다. 관측과 q의 시간 거리·관측 간 배치·잡음 후보에 따라 정해진다. 따라서 μGP는 최근 값들의 단순 평균과 같지 않다.</p>
<div class="formula">(ℓ*,η*) = argmax [−½ zᵀ A⁻¹z − ½ log|A| − (n/2)log(2π)]<br>ℓ ∈ {0.005, 0.01, 0.02, 0.04, 0.08} s<br>η ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹} &nbsp;;&nbsp; ε = 10⁻⁸</div>
<p>길이척도와 정규화 잡음 분산은 query마다 이 국소 허용 관측만으로 후보 중 선택한다. η는 표준편차가 아니라 A의 대각에 더하는 분산 항이다. 이력이 한 개이거나 값의 분산이 0이면 평균을 사용하고, 이력이 없으면 GP 출력을 만들지 않는다. 현재 경로는 선형 기울기를 별도로 연장하는 평균 함수를 더하지 않는다.</p>
<h3>3. 보정 트리가 읽는 24개 특징</h3>
<div class="scroll"><table><thead><tr><th>묶음</th><th>내용</th></tr></thead><tbody>
<tr><th>CES/GP 이력 10개</th><td>격자 시간 간격, 실제 관측 나이, 마지막 허용 CES, GP−마지막 CES, 그 절댓값, 최근 최대 10개 허용 CES의 평균·표준편차·마지막 값−평균·최근 두 값 차이·개수.</td></tr>
<tr><th>현재 fast 8개</th><td>BES/ECEI 각각 TRAIN 통계로 채널별 표준화한 배열 평균을 만들고, 현재 수준·직전 10행 평균과의 차이·그 10행의 표준편차·직전 행과의 차이를 사용한다.</td></tr>
<tr><th>anchor 비교 6개</th><td>BES/ECEI 각각 마지막 실제 CES 시점의 이동평균 수준, 현재 이동평균−anchor 이동평균, 양수인 원신호 이동평균끼리의 log 비율. 미래 창이나 현재 CES 정답을 읽지 않는다.</td></tr>
</tbody></table></div>
<div class="formula">z_c(t) = [x_c(t) − μc,TRAIN] / [sc,TRAIN + 10⁻¹²]<br>b(t) = (1/C) Σc z_c(t)<br>b̄past(t) = (1/10) Σⱼ₌₁¹⁰ b(t−j)<br>fast 4개 = [b(t), b(t)−b̄past(t), √{(1/10)Σⱼ₌₁¹⁰[b(t−j)−b̄past(t)]²}, b(t)−b(t−1)]</div>
<p>위 식은 BES 또는 ECEI 배열에 각각 적용한다. t−j는 같은 연속 구간의 j개 전 행이다. fast 특징의 직전 10행 평균은 현재 행을 제외한다. anchor 비교에 쓰는 이동평균은 현재 행을 포함한 최근 최대 10행이고, 유효 창이 다섯 행보다 짧으면 결측 처리한다. CES 이력 평균은 최근 최대 10개 ‘허용 관측’의 평균이므로, fast의 10개 격자 행 평균과 다르다.</p>
<h3>4. TRAIN에서 일곱 조건을 동일 가중해 잔차 학습</h3>
<div class="formula">R = {D10, D50, D100, D300, D650, D1000, S}<br>eᵣᵢ = yᵣᵢ − μGP,r(qᵢ) &nbsp;;&nbsp; N = Σᵣ nᵣ &nbsp;;&nbsp; ωᵣᵢ = N/(7nᵣ)<br><b>f̂ ≈ argminf (1/N) Σᵣ Σᵢ ωᵣᵢ [eᵣᵢ − f(xᵣᵢ)]²</b><br>동일한 식: (1/7) Σᵣ [(1/nᵣ) Σᵢ (eᵣᵢ − f(xᵣᵢ))²]</div>
<p>행 수가 많은 조건이 학습을 지배하지 않도록 각 조건의 총 가중치를 같게 한다. 같은 원래 query라도 조건별 GP·age·anchor 특징과 잔차는 다를 수 있다. HistGradientBoostingRegressor의 boosting 반복은 100회이고 early stopping은 끈다. 조건 라벨을 특징으로 주지 않고, K10은 이 공유 모델의 학습에 넣지 않는다. 각 검증 단위마다 보정 모델 하나가 있고, 일곱 모델을 평균하는 구조는 아니다.</p>
<h3>5. 추론: 고정한 보정을 GP에 더한다</h3>
<div class="formula"><b>ŷ(q) = μGP(q) + f̂(xhistory(q), xfast(q), xanchor(q))</b></div>
<p>GP는 현재 허용된 국소 이력으로 다시 계산하고, HGB는 TRAIN에서 고정한 모델을 호출한다. 실제 관측이 없는 동안 보정은 계속 계산하되, 이 공유 기준의 CES 버퍼에는 출력 ŷ를 되먹이지 않는다. F를 학습한 현재 고정 모델을 F와 L5에 각각 채점하는 것이며, L5 채점 때문에 추론 때 미래 CES를 사용하는 것은 아니다.</p>
<p class="source">구현 근거: b131_residual_gate/gp131.py, b133_recursive/engine133.py·data133.py, b105_merit/trees105.py, b73_targets/stage_trees.py·common.py, b75_availability/common75.py. 실제 파일 해시는 생성 manifest에 기록한다.</p></section>

<section id="averages"><h2>결과표의 평균과 95% 구간을 구하는 식</h2>
<h3>한 설계·시나리오·표적·구간의 MSE</h3>
<div class="formula">MSEm = (1/n) Σᵢ₌₁ⁿ [ŷm(qᵢ) − y(qᵢ)]² &nbsp;;&nbsp; RMSEm = √MSEm<br><b>ΔMSE(%) = 100 × [MSE후보 / MSE공유GP+fast − 1]</b><br>감소율(%) = −ΔMSE(%)</div>
<p>현재 비교표는 동일한 채점 행에서 계산한 <b>행 단위 평균</b>이다. 방전별 MSE를 동일 가중해 평균한 값이 아니므로, 적격 행이 많은 방전은 점추정에 더 많이 기여한다. ‘all’은 해당 시나리오의 적격 채점 구간 전체이며, 여섯 시나리오나 네 설계의 평균이라는 뜻이 아니다. 현재 표에는 네 설계를 한 점수로 합친 평균을 새로 만들지 않았다.</p>
<h3>과거 부록 B132의 ‘네 설계 × 일곱 조건 평균’</h3>
<div class="formula">MSĒm = (1/28) Σᵥ₌₁⁴ Σᵣ∈R MSEm,v,r<br>ΔMSE평균(%) = 100 × [MSĒ후보 / MSĒ당시등록기준 − 1]</div>
<p>먼저 각 설계·조건 안에서 MSE를 구하고, 그 셀들을 동일 가중 평균한 뒤 비율을 구한다. <b>조건별 개선율 28개의 산술평균과는 다르다.</b> 부록의 당시 등록 기준은 각 대조 이름에 적혀 있으며, 현재의 공유 기준으로 소급해 바꾸지 않는다.</p>
<h3>군집 bootstrap</h3>
<div class="formula">Sg,m = Σᵢ∈g [ŷm(qᵢ)−y(qᵢ)]² &nbsp;;&nbsp; ng = 군집 g의 채점 행 수<br>(B₁,…,BG) ∼ Multinomial(G; 1/G,…,1/G)<br>MSEm* = [Σg Bg Sg,m] / [Σg Bg ng]<br>Δ* = 100 × [MSE후보* / MSE기준* − 1]<br>95% 구간 = [Q0.025(Δ*), Q0.975(Δ*)], &nbsp; 20,000회</div>
<p>같은 재표집 가중치를 후보와 기준에 함께 적용한다. 점추정은 원본 채점 행에서 계산하고, 구간의 중앙값으로 바꾸지 않는다. 군집은 앞서 설명한 shot 군집이며, 개별 행을 독립 표본처럼 다시 뽑지 않는다. 부록의 다중 셀 평균은 각 draw에서도 셀별 MSE를 먼저 구해 같은 동일 가중 평균 규칙을 적용한다. 현재 구간은 고정 저장 모델의 점별 탐색 구간이며, 재학습·전체 fold·모델 선택·다중 비교 불확실도까지 포함한 구간은 아니다.</p>
<p class="source">현재 점수/구간: b133_shared_reference/compare_shared133.py. 과거 B132 평균: b131_residual_gate/common131.py의 bootstrap, b132_scenario_scale/run132.py의 all7 셀 선택. 표적 L5는 이후 다섯 행의 중앙값으로, 산술평균이 아니다.</p></section>
'''
def load(rel,optional=False):
    p=ROOT/rel
    if optional and not p.exists():return None
    raw=p.read_bytes();value=json.loads(raw.decode('utf8'))
    INPUTS[rel]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)};return value
def live(pid):
    if os.name!='nt':return None
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD);kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes=(wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD));kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return False
    try:
        code=wintypes.DWORD();return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
    finally:kernel.CloseHandle(handle)
def esc(x):return html.escape(str(x),quote=True)
def n(x):return f'{int(x):,}'
def pct(x):return f'{x:.2f}%'
def effect(v):
    if not v:return '<span class="muted">NOT RUN</span>'
    p=v['MSE_change_percent'];lo,hi=v['ci95'];excluded=v['excludes_zero']
    assert excluded==bool(lo>0 or hi<0)
    cls='lower' if excluded and hi<0 else 'higher' if excluded else 'uncertain'
    return f'<span class="estimate {cls}">{p:+.2f}%</span><small>[{lo:+.2f}, {hi:+.2f}] · 0 {"제외" if excluded else "포함"}</small>'
def main():
    for rel in (
        'ces_prediction/experiments/b73_targets/designs.py','ces_prediction/experiments/b85_unified/common85.py',
        'ces_prediction/experiments/b85_unified/data85.py','ces_prediction/experiments/b105_merit/common105.py',
        'ces_prediction/experiments/b105_merit/trees105.py','ces_prediction/experiments/b131_residual_gate/gp131.py',
        'ces_prediction/experiments/b133_recursive/engine133.py','ces_prediction/experiments/b133_recursive/data133.py',
        'ces_prediction/experiments/b73_targets/stage_trees.py','ces_prediction/experiments/b73_targets/common.py',
        'ces_prediction/experiments/b75_availability/common75.py','ces_prediction/experiments/b131_residual_gate/common131.py',
        'ces_prediction/experiments/b132_scenario_scale/run132.py','ces_prediction/experiments/b133_shared_reference/compare_shared133.py'):
        raw=(ROOT/rel).read_bytes();INPUTS[rel]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'role':'Read-only implementation source for explanatory formulas; never imported or executed by this presentation generator.'}
    original=load('docs/paper/b133_recursive.json');reference=load('docs/paper/b133_direct_reference.json')
    shared=load('docs/paper/b133_shared_reference.json');shared_audit=load('docs/paper/b133_shared_checks.json')
    assert shared_audit['all_pass'] and shared_audit['result_sha256']==INPUTS['docs/paper/b133_shared_reference.json']['sha256']
    baseline_audit=load('data/.b133/audit.json');reference_audit=load('docs/paper/b133_reference_checks.json')
    assert baseline_audit['all_pass'] and reference_audit['all_pass']
    assert reference_audit['result_sha256']==INPUTS['docs/paper/b133_direct_reference.json']['sha256']
    assert load('data/.b133/readout.json')==original
    assert baseline_audit['report_sha256']==INPUTS['data/.b133/readout.json']['sha256']
    recipe=load('data/.b133/replay_complete.json');b130=load('docs/paper/b130_activity_clock.json')
    b131=load('docs/paper/b131_residual_gate.json');b132=load('docs/paper/b132_scenario_scale.json')
    grid=load('docs/paper/file_rules.json')['grid'];missing=load('docs/paper/ppcf/fig_missing.json');b70=load('docs/paper/b70_d1.json')
    status=load('data/.b134/workflow/status.json',True) or {};progress=load('data/.b134/progress.json',True) or {}
    planned=load('data/.b134/workflow/started.json',True) or {};runtime=load('data/.b134/workflow/stream1/qualification.json',True) or {}
    complete=[]
    for p in sorted((ROOT/'data/.b134/fits').glob('*/*/complete.json')):
        info=load(p.relative_to(ROOT).as_posix());complete.append({'unit':p.parent.parent.name,'family':p.parent.name,'info':info})
    fits=sum(2 if 'epochs' in a['info'] else sum(isinstance(v,dict) and 'model_sha256' in v for v in a['info'].values()) for a in complete)
    parent_live=live(status['pid']) if 'pid' in status else False
    child_live=live(status['child_pid']) if 'child_pid' in status else False
    units=('V1_r2_k0','V2_s1_k0','V3_q3','V4a');unit_labels=('V1 계열 · 내부 VAL','V2 계열 · 내부 VAL','V3 계열 · 내부 VAL','V4 계열 · 내부 VAL')
    model_labels={
      'GPfast|observed':'GP+fast · D10 학습 / 실제 CES만', 'shared|observed':'GP+fast · 7조건 공유 학습 / 실제 CES만',
      'C|observed':'C 손실 가중 · 실제 CES만','D|observed':'D 잔차 정규화 · 실제 CES만',
      'LSTM|observed':'LSTM · 실제 CES만','TCN|observed':'TCN · 실제 CES만',
      'GPfast|feedback':'GP+fast · 단순 되먹임','LSTM|feedback':'LSTM · 단순 되먹임','TCN|feedback':'TCN · 단순 되먹임',
      'GPfast|aware':'GP+fast · 실제 나이 보존 + 복귀 정리','LSTM|aware':'LSTM · 실제 나이 보존 + 복귀 정리','TCN|aware':'TCN · 실제 나이 보존 + 복귀 정리',
      'GP_to_LSTM|aware':'고정 전환 GP→LSTM','LSTM_to_GP|aware':'고정 전환 LSTM→GP','blend_half|aware':'고정 반반 혼합',
      'LSTM_focused|observed':'장기학습 direct LSTM · V1만','LSTM_anchor|observed':'장기학습 anchor LSTM · V1만'}
    family_labels={'hold':'Hold','GP':'순수 인과 GP','GPfast':'GP+fast · D10 학습','shared':'GP+fast · 7조건 공유 학습','C':'C 손실 가중','D':'D 잔차 정규화','LSTM':'LSTM','TCN':'TCN'}
    policy_labels={'observed':'실제 CES 이력만','feedback':'단순 되먹임','purge':'되먹임 + 복귀 정리','aware':'실제 관측 나이 보존 + 복귀 정리'}
    for record in original['results'].values():
        for name in record.get('names',[]):
            if name not in model_labels:
                family,policy=name.split('|');model_labels[name]=family_labels.get(family,family)+' · '+policy_labels.get(policy,policy)
    refs=('GPfast|observed','shared|observed','LSTM|observed','TCN|observed')
    compact={}
    for key,record in original['results'].items():
        if record['status']!='EVALUATED':compact[key]={'status':record['status']};continue
        data={'status':'EVALUATED','rows':record['rows'],'clusters':record['clusters'],
              'metrics':{k:v for k,v in record['metrics'].items() if k in model_labels},'contrasts':{}}
        for source,values in (('original',record['contrasts']),('reference',reference['results'][key]['contrasts']),('shared',shared['results'][key]['contrasts'])):
            for pair,v in values.items():
                a,b=pair.split('_vs_')
                if a in model_labels and b in refs:data['contrasts'][pair]={**v,'source':source}
        compact[key]=data
    def contrast(key,pair):
        value=shared['results'].get(key,{}).get('contrasts',{}).get(pair)
        if value is None:value=reference['results'].get(key,{}).get('contrasts',{}).get(pair)
        if value is None:value=original['results'].get(key,{}).get('contrasts',{}).get(pair)
        return value
    overview=[]
    for unit,label in zip(units,unit_labels):
        a=contrast(unit+'|normal|F|all','LSTM|observed_vs_shared|observed')
        b=contrast(unit+'|normal|F|all','TCN|observed_vs_shared|observed')
        c=contrast(unit+'|gap500|F|blackout','LSTM|observed_vs_shared|observed')
        d=contrast(unit+'|gap500|F|blackout','TCN|observed_vs_shared|observed')
        overview.append('<tr><th>'+label+'</th>'+''.join('<td>'+effect(v)+'</td>' for v in (a,b,c,d))+'</tr>')
    method_rows=[]
    for name,v,interpret in [
        ('B130 활동도 시간 워핑 GP → 원 GP',b130['contrasts']['all']['Ga_vs_G0'],'고정한 워핑 후보의 결과. 모든 비정상 GP 가설을 폐기한 실험은 아님.'),
        ('B131 나이×분산 gate → 공유 원 모델',b131['contrasts']['mixture']['all']['age_variance_vs_raw'],'사후 잔차 축소 pilot. 보정된 Bayesian fusion으로 해석하지 않음.'),
        ('B132 C700 → 같은 용량의 공유 원 모델',b132['contrasts']['all7']['weighted700_vs_mixture700'],'기존 일곱 조건·네 설계 동일 가중의 보고값 F 비교.'),
        ('B132 D700 → 같은 용량의 공유 원 모델',b132['contrasts']['all7']['normalized700_vs_mixture700'],'표적/출력 크기 정규화의 효과. C와 별도 대조.'),
        ('B132 D700 → C700',b132['contrasts']['all7']['normalized700_vs_weighted700'],'정규화 자체가 손실 가중보다 추가 이득을 주는지.'),
        ('B132 D700 → 기존 조건별 GP+fast',b132['contrasts']['all7']['normalized700_vs_specialized100'],'공유 원 모델 대비 개선과 기존 조건별 모델 교체 근거는 다름.')]:
        method_rows.append('<tr><th>'+esc(name)+'</th><td>'+effect(v)+'</td><td>'+esc(interpret)+'</td></tr>')
    count=grid['grid_rows'];removed=grid['leading_rows_t0_without_ces']+grid['trailing_rows_without_ces'];spikes=b70['mixture']['values_above_3keV_inclusive_grid']
    data_rows=[]
    for target,label in (('CES_TI','Ti'),('CES_VT','토로이달 회전')):
        rec=missing[target];nan=round(count*rec['missing_pct']/100);held=round(count*rec['held_pct_of_grid']/100)
        data_rows.append(f'<tr><th>{label}</th><td>{n(nan)} · {pct(rec["missing_pct"])}</td><td>{n(held)} · {pct(rec["held_pct_of_grid"])}</td></tr>')
    hybrid_screens=[g for r in reference['results'].values() for g in r.get('hybrid_screen',{}).values()]
    assert hybrid_screens;screen_pass=sum(g['exploratory_followup_support'] for g in hybrid_screens)
    stamp=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    active='실행 확인' if parent_live and child_live else '완료' if status.get('state')=='verified_complete' else '실행 상태 재확인 필요'
    current=f'{progress.get("unit","—")} / {progress.get("family",progress.get("phase","—"))} · epoch {progress.get("epoch","—")} · batch {progress.get("batch","—")}/{progress.get("batches","—")}'
    history_rows=[]
    for a in complete:
        info=a['info'];ep=info.get('epochs','트리 학습');history_rows.append(f'<tr><td>{esc(a["unit"])}</td><td>{esc(a["family"])}</td><td>{esc(ep)}</td><td>{esc(info.get("device","CPU"))}</td></tr>')
    payload={'units':list(units),'unitLabels':list(unit_labels),'models':model_labels,'scopes':compact}
    source_list=''.join('<li><a href="'+esc(Path(k).name)+'">'+esc(Path(k).name)+'</a></li>' for k in INPUTS if k.startswith('docs/paper/') and '/ppcf/' not in k)
    cards=f'''<div class="cards"><article><span>완료된 평가</span><strong>{n(len(recipe['files']))}</strong><p>고정 모델 전체 경로 replay<br>원본·추가 비교 독립 검산 완료</p></article><article><span>개선 학습 완료</span><strong>{n(fits)} / {n(planned.get('planned_production_fits',0))}</strong><p>완료 영수증 기준. 현재 단계는 아래에 별도 표시.</p></article><article><span>고정 융합의 후속 판정</span><strong>{n(screen_pass)} / {n(len(hybrid_screens))}</strong><p>여러 구간의 탐색적 판정 수. 독립 실험 수가 아니며 자동 채택 기준도 아님.</p></article></div>'''
    document='''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KSTAR CES 연구 현황</title><style>
:root{--ink:#182c3a;--muted:#5d6c78;--line:#dce4e8;--teal:#087b76;--paper:#fff;--bg:#eff3f5}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif;line-height:1.65}header{background:#142b39;color:white;padding:45px max(5vw,24px) 32px}header p{max-width:900px;color:#c9d7df}h1{font-size:clamp(27px,4vw,43px);line-height:1.35;margin:12px 0}h2{font-size:25px;margin:0 0 16px}h3{font-size:18px;margin:20px 0 8px}a{color:#116d85}nav{display:flex;gap:17px;flex-wrap:wrap;background:white;padding:13px max(5vw,24px);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:2}nav a{text-decoration:none;font-size:14px}main{max-width:1320px;margin:auto;padding:25px 24px 55px}section{background:white;border:1px solid var(--line);border-radius:13px;margin-bottom:22px;padding:27px;scroll-margin-top:80px}p{margin:10px 0}.eyebrow{letter-spacing:.14em;font-size:12px;color:#7fe1d1}.muted,small{color:var(--muted)}small{display:block;font-size:12px;white-space:nowrap}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:22px}.cards article{padding:22px;background:#fff;border:1px solid var(--line);border-radius:12px}.cards article>span{font-size:13px;color:var(--muted)}.cards strong{display:block;font-size:34px;line-height:1.4}.cards p{font-size:13px;margin:5px 0 0}.note{padding:15px 18px;border-left:4px solid #d5a145;background:#fff8e9;border-radius:4px;margin:17px 0}.good{border-left-color:var(--teal);background:#eef8f6}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:12px 11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}thead th{background:#f2f6f7;font-weight:600}tbody th{font-weight:500;min-width:130px}.estimate{font-variant-numeric:tabular-nums;font-weight:700;white-space:nowrap}.lower{color:#06736a}.higher{color:#ad4a35}.uncertain{color:#455a69}.controls{display:flex;gap:14px;flex-wrap:wrap;padding:15px;background:#f4f7f8;border-radius:8px;margin:16px 0}label{font-size:13px;display:flex;flex-direction:column;gap:5px}select,button{font:inherit;padding:9px;border:1px solid #bccbd3;border-radius:6px;background:#fff;color:var(--ink)}button{cursor:pointer}.pill{display:inline-block;padding:3px 9px;border-radius:20px;background:#e5f2ee;color:#11695e;font-size:12px}code{background:#f1f4f6;padding:2px 4px;border-radius:3px;word-break:break-word}.flow{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:16px 0}.flow b{background:#eef4f6;padding:11px 14px;border-radius:6px}.source{font-size:12px;color:var(--muted)}details{margin:14px 0}summary{cursor:pointer;font-weight:600}footer{font-size:12px;color:var(--muted);padding-top:15px}ul,ol{padding-left:22px}.statusline{font-size:16px;font-weight:600}.source li{word-break:break-word}@media(max-width:720px){main{padding:15px 10px}section{padding:20px 15px}.cards,.grid{grid-template-columns:1fr}header{padding:30px 20px}nav{position:static;padding:12px 20px;gap:12px}th,td{padding:9px 8px}.cards strong{font-size:28px}}@media print{body{background:white}nav,button{display:none}header{background:white;color:var(--ink);padding:0 0 15px}header p{color:var(--muted)}main{padding:0;max-width:none}section{break-inside:avoid;border-radius:0;padding:16px}.cards{gap:8px}.scroll{overflow:visible}table{font-size:10px}small{font-size:9px}a{color:inherit;text-decoration:none}}
</style></head><body><header><div class="eyebrow">KSTAR · CAUSAL CES NOWCASTING</div><h1>현재까지의 연구와<br>다음에 확인할 것</h1><p>pedestal-top 측정선의 보고 이온온도를, 현재까지 허용된 CES 이력과 BES/ECEI로 추정한다. 일반 nowcasting 정확도를 중심에 두고, 관측이 끊기는 상황의 재귀 운용을 적용 검증으로 다룬다.</p><div class="source" style="color:#b5cbd7">__STAMP__ 수집 스냅샷 · 자동 실시간 페이지가 아님</div></header><nav><a href="#summary">결론</a><a href="#data">데이터</a><a href="#models">모델</a><a href="#evidence">핵심 비교</a><a href="#explorer">조건별 수치</a><a href="#history">연구 흐름</a><a href="#current">진행 상황</a><a href="#sources">출처</a><button onclick="window.print()">인쇄</button></nav><main>
__CARDS__
<section id="summary"><h2>비교 기준을 공유 GP+fast로 통일</h2><p><b>기준: GP+fast · 7조건 공유 학습 / 실제 CES 이력만.</b> 정상·희소·중단·복귀에서 모든 저장 모델과 운용 정책을 같은 기준에 비교한다. 음수는 기준보다 작은 MSE, 양수는 큰 MSE다.</p><ol><li><b>이 기준에도 gradient boosting이 들어 있다.</b> 국소 GP의 예측에 이력·BES/ECEI 특징을 읽는 잔차 트리의 보정을 더한다. 단순 GP와 혼동하지 않는다.</li><li><b>‘실제 CES만’은 이력 버퍼의 출처다.</b> CES 버퍼에는 실제 허용 관측만 넣고 자기 추정값은 넣지 않는다. 고속 BES/ECEI 입력은 계속 사용한다.</li><li><b>‘7조건 공유’는 보정 트리의 학습 방식이다.</b> D10·D50·D100·D300·D650·D1000·S를 혼합해 하나의 트리를 학습했다. 일곱 모델의 평균이나 현재 조건 라벨의 입력이 아니다.</li><li><b>되먹임·융합·추가 학습도 이 기준에 비교한다.</b> 아래 완료 결과는 저장 모델의 고정 경로 평가이며, 진행 중인 개선 학습의 성능 결론은 아직 별도다.</li></ol><div class="note">이미 읽은 자료를 재사용한 탐색 결과다. 새 미오염 TEST 검증이나 제어 안정성의 입증이 아니다. 네 검증 설계를 동등하게 보고한다.</div></section>
<section id="data"><h2>데이터와 정답의 의미</h2><p>원본 <b>__FILES__개 방전 파일</b>에서 확인된 첫·끝 경계 표식 __REMOVED__행을 제외한 <b>__GRID__행</b>이 집계 격자다. 표식은 측정 행으로 세지 않는다. 실제 측정 구간 안의 NaN은 남겨 결측에 포함한다.</p><div class="scroll"><table><thead><tr><th>표적</th><th>원기록 NaN / 전체 격자</th><th>정확히 같은 수치의 반복 / 전체 격자</th></tr></thead><tbody>__DATA_ROWS__</tbody></table></div><p>Ti 상한 초과 기록은 __SPIKES__행: 전체 격자 __SPIKE_GRID__ / 비결측 Ti 중 __SPIKE_FINITE__. 이는 사전 설정한 제외 기준이며, 수치만으로 모든 행의 저광량 피팅 발산이나 비물리성을 확정하지 않는다.</p><div class="grid"><div><h3>F: 현재 프레임 보고값</h3><p>현재 행의 CES 보고값. 예측 입력에서는 가리고 채점 정답으로 사용한다. 실제 이온온도의 독립적 참값이라는 뜻은 아니다.</p></div><div><h3>L5: 이후 보고값의 중앙값</h3><p>다음 다섯 행 중 유효 보고가 셋 이상일 때의 중앙값. 미래 값은 정답 생성에만 사용한다. 현재 상태나 무잡음 참값과 동일시하지 않는다.</p></div></div><p class="source">held 판정은 같은 연속 구간의 직전 유효 수치와 동일한 기록을 찾는 운용 규칙이다. 장비 로그를 직접 확인해 모든 반복의 원인을 증명한 것은 아니다. 원자료 파일 수와 실제 학습·채점 적격 방전 수는 구분한다.</p></section>
<section id="models"><h2>무엇을 비교하는가</h2><div class="flow"><b>허용된 과거 CES</b><span>→</span><b>국소 인과 GP</b><span>＋</span><b>현재까지의 빠른 진단 보정</b><span>→</span><b>현재 보고값 추정</b></div><div class="scroll"><table><thead><tr><th>이름</th><th>구조와 역할</th><th>구분해야 할 점</th></tr></thead><tbody><tr><th>GP+fast</th><td>최근 허용 CES 최대 16개의 국소 GP + 이력·fast·anchor 스칼라를 읽는 잔차 트리</td><td>D10 조건별 학습, 7조건 공유 학습은 서로 다른 모델</td></tr><tr><th>C / D</th><td>C는 TRAIN 위험 척도에 따른 손실 가중, D는 잔차 표적·출력 정규화</td><td>새 물리 법칙이나 보정된 Bayesian posterior가 아님</td></tr><tr><th>LSTM</th><td>주 비교는 1층·hidden 64의 단일 LSTM. direct/anchor 장기학습 모델은 V1 추가 대조</td><td>현재 native 미세조정은 신경망 자체 학습. LSTM+boosting 결과와 혼용하지 않음</td></tr><tr><th>TCN</th><td>인과 dilated convolution과 anchor 입력을 갖는 저장 모델</td><td>모델 계열 전체가 아니라 고정 checkpoint와 후속 학습 recipe의 비교</td></tr></tbody></table></div><div class="grid"><div><h3>실제 이력만 직접 조건화</h3><p>결측 동안 새 출력은 계속 만들지만 GP/입력 이력에는 실제 허용 CES만 남긴다. 실제 관측 나이가 증가한다.</p></div><div><h3>자기 추정값 되먹임</h3><p>현재 출력이 다음 시점의 입력이 된다. 실제/추정 출처와 시각을 구분하고, 각 모델·융합의 고유 출력 경로를 처음부터 굴려 평가한다.</p></div></div><p><b>D10</b>은 약 직전 프레임까지의 CES 허용 규칙이고, <b>K10</b>은 열 프레임마다 하나를 남기는 가용성 모사다. 이력 10개를 뜻하지 않는다. 모든 규칙에서 현재 정답 CES와 미래 CES는 입력에서 제외한다.</p></section>
<section id="evidence"><h2>핵심 결과: 모두 공유 GP+fast 직접 조건화 대비</h2><p>보고값 F, 저장된 고정 모델. 네 열 모두 같은 <b>7조건 공유 GP+fast · 실제 CES 이력만</b>이 기준이다. 셀은 MSE 변화율과 95% 군집 구간. 음수는 오차 감소, 양수는 증가이며 0 포함 여부를 함께 표시한다.</p><div class="scroll"><table><thead><tr><th>검증 설계</th><th>정상 관측<br>LSTM 직접</th><th>정상 관측<br>TCN 직접</th><th>500 ms 중단 중<br>LSTM 직접</th><th>500 ms 중단 중<br>TCN 직접</th></tr></thead><tbody>__OVERVIEW__</tbody></table></div><div class="note good">되먹임과 고정 융합을 포함한 모든 저장 후보는 아래 표에서 같은 기준으로 확인한다. D10 전용 GP+fast 대비 감소를 공유 GP+fast 대비 감소로 해석하지 않는다. 이 비교만으로 되먹임 자체의 효과나 자동 교체·융합 채택을 결론내리지 않는다.</div><p class="source">출처: b133_shared_reference.json · B133 ADDENDUM4. 저장 예측을 재사용해 공통 채점 행에서 계산한 paired contrast다. 기존 등록 판정은 보존하며, 이 추가 탐색의 구간은 선택·재학습·다중 비교 불확실도를 포함하지 않는다.</p></section>
<section id="explorer"><h2>조건별 수치를 직접 확인</h2><p>네 검증 설계를 항상 나란히 표시한다. 기준 모델을 바꿨을 때 직접 paired 구간이 없는 칸은 <b>비교 NOT RUN</b>으로 남긴다. 두 개의 개별 MSE 구간만으로 모델 차이를 판정하지 않는다.</p><div class="controls"><label>채점 표적<select id="target"><option>F</option><option>L5</option></select></label><label>가용 조건<select id="scenario"><option value="normal">정상 관측</option><option value="K10">K10 반복 희소 관측</option><option value="gap100">100 ms 중단·복귀</option><option value="gap500" selected>500 ms 중단·복귀</option><option value="gap1000">1,000 ms 중단·복귀</option><option value="free3000">최대 3초 중단</option></select></label><label>채점 구간<select id="phase"></select></label><label>비교 기준<select id="reference"><option value="GPfast|observed">D10 학습 GP+fast · 실제 이력만</option><option value="shared|observed" selected>7조건 공유 GP+fast · 실제 이력만</option><option value="LSTM|observed">LSTM · 실제 이력만</option><option value="TCN|observed">TCN · 실제 이력만</option></select></label><label>표시<select id="metric"><option value="change">기준 대비 MSE 변화율</option><option value="absolute">절대 MSE × 10³ eV²</option></select></label></div><p id="explainer" class="source"></p><div class="scroll"><table id="resultTable"></table></div><p class="source">셀에 마우스를 올리면 JSON 출처 경로를 볼 수 있다. aware는 실제 관측 나이 보존·복귀 이력 정리 정책이며, 고정 모델의 입력 의미를 바꾸는 개입이다. 그 정책이 항상 더 정확하다고 가정하지 않는다.</p></section>
<section id="history"><h2>연구 흐름과 지금까지의 통제 실험</h2><div class="scroll"><table><thead><tr><th>단계</th><th>다룬 질문</th><th>현재 해석 범위</th></tr></thead><tbody><tr><th>기본 GP·fast 증분·가용 규칙</th><td>CES 이력 너머의 fast 정보, 지연·희소성, 방전 분할과 시간순 검증</td><td>논문의 원래 nowcasting 질문을 유지. 원고·기존 검증표가 원천 기록.</td></tr><tr><th>TCN·LSTM 비교</th><td>시간 구조와 anchor 표현, 학습 예산, 저장 모델 비교</td><td>고정 checkpoint와 recipe의 결과. 모든 신경망의 가능성을 폐기하는 시험이 아님.</td></tr><tr><th>물리 제약·관측기 후보</th><td>양수성·완화·NBI 기억·노출 판독과 같은 후보 구조</td><td>열수송 PDE나 수송 계수를 식별한 PINN으로 해석하지 않음. B125는 중단, B128은 미실행 상태를 별도로 보존.</td></tr><tr><th>B129 GP 해부</th><td>국소 평균·기울기·가중치·허용 이력과 행 대응</td><td>정답을 사용한 사후 oracle은 실현된 인과 estimator가 아님.</td></tr><tr><th>B130–B132</th><td>활동도 워핑, 사후 gate, C/D 재학습을 각각 통제</td><td>원 모델·상수/시간 대조·기존 조건별 대조를 구분. 한 후보의 판정으로 계열 전체를 폐기하지 않음.</td></tr><tr><th>B133 → B134</th><td>직접/재귀 운용 비교 → 각 계열의 재귀 노출 학습</td><td>완료된 고정 모델 비교와 진행 중인 개선 학습을 분리.</td></tr></tbody></table></div><h3>고정한 방법론 대조의 수치</h3><div class="scroll"><table><thead><tr><th>후보 → 기준</th><th>MSE 변화율 · 95% 구간</th><th>읽는 법</th></tr></thead><tbody>__METHOD_ROWS__</tbody></table></div><p class="source">B130–B132의 등록 전체 평균 판독. 규칙 집합·분모·검증 범위를 바꾸어 서로의 숫자를 직접 우열로 연결하지 않는다. 세부 설계별 수치는 원 보고서에 있다.</p></section>
<section id="current"><h2>현재 진행 중인 개선 학습</h2><span class="pill">__ACTIVE__</span><p class="statusline">__CURRENT__</p><p>상태 수집 시각: __STAMP__. __FITS__ / __PLANNED__개 학습 완료. 현재 배치·epoch는 완료 학습 수에 포함하지 않는다. 이 HTML은 고정 스냅샷이다.</p><div class="note">현재 실험은 고정 예산의 노출 학습 비교다. 시간·epoch 제한을 충분한 학습이나 성능 상한의 근거로 쓰지 않는다. 학습 곡선과 TRAIN 내부 검증을 통해 후속 연장 여부를 판단해야 한다.</div><div class="grid"><div><h3>짝지은 두 학습 방식</h3><ul><li>실제 허용 CES 이력만으로 학습하는 대조</li><li>자기 예측이 섞인 이력으로 학습하는 재귀 노출</li><li>같은 TRAIN 분할·결측 일정·정답·paired update 예산</li><li>LSTM/TCN native 미세조정, GP 잔차 트리 재학습</li></ul></div><div><h3>그다음 평가</h3><ol><li>TRAIN 내부에서 실제 혼합 경로를 굴려 가중치 고정</li><li>정상·희소·중단·복귀에서 각자 자기 출력으로 재평가</li><li>직접 조건화 GP+fast와 강한 단일 대조까지 비교</li><li>독립 검산 뒤 결과 기록. 채택·실시간성은 별도 판정</li></ol></div></div><details><summary>완료된 학습 영수증</summary><table><thead><tr><th>설계</th><th>계열</th><th>완료 epoch / 종류</th><th>장치</th></tr></thead><tbody>__HISTORY_ROWS__</tbody></table></details><p class="source">재부팅 이전에 저장되지 않은 TCN 배치는 복원됐다고 주장하지 않는다. 현재는 독립 segment 배치마다 paired 모델·옵티마이저·난수·누적 상태를 저장한다. 가속 후보는 수치·기울기·갱신·실측 속도 검사를 통과할 때만 채택한다. 현재 장치·선택: __BACKEND__. 누적 배치 처리시간은 단일 query 10 ms 검증이 아니다.</p></section>
<section id="sources"><h2>출처와 갱신</h2><p>아래 결과 파일을 읽어 생성했으며, 새 모델 채점이나 미등록 contrast를 계산하지 않았다. 숫자는 저장 JSON에서 가져왔다. 데이터 집계는 저장 비율·행 수의 산술 환산이다.</p><ul class="source">__SOURCES__<li><a href="research_brief_sources.json">생성 시 입력 해시·출력 검증 목록</a></li><li><a href="../../PAPER_DESIGN.md">고정 논문 목적·정의</a> · <a href="research_direction_20261122.md">후속 연구 방향</a> · <a href="b134_plan.md">현재 학습 계획</a></li><li><a href="../reference/nnces_source.md">NN-CES 로컬 원천 판독</a> · <a href="fable_deep_review/05_completed_fusion_evidence.md">RTCAKENN 등 기존 문헌 대조</a></li></ul><p>갱신 명령: 저장소 루트에서 <code>py docs/paper/build_research_brief.py</code></p><footer>내용은 이 파일 하나로 오프라인 열람 가능하다. 출처 링크는 저장소 폴더 구조를 유지할 때 열린다. 새 데이터에서의 확인, 보정된 물리적 참값, 제어 안정성, 단일 query 실시간성, 논문 게재 확률을 확립한 자료가 아니다.</footer></section></main>
<script id="reportData" type="application/json">__PAYLOAD__</script><script>
const data=JSON.parse(document.getElementById('reportData').textContent);const $=id=>document.getElementById(id);
const phases={all:'전체 적격 구간',blackout:'관측 중단 중',recovery:'실제 관측 복귀 후 전체',return_first:'복귀 직후 약 50 ms',return_later:'복귀 후 약 50~300 ms',blackout_or_0_100ms:'중단 후 0~100 ms','100_500ms':'중단 후 100~500 ms','500_1000ms':'중단 후 500~1,000 ms','1000_3000ms':'중단 후 1,000~3,000 ms'};
const fmt=x=>(x>=0?'+':'')+x.toFixed(2);function safe(x){return String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function options(){const s=$('scenario').value;const keys=Object.keys(data.scopes).filter(k=>k.startsWith(data.units[0]+'|'+s+'|'+$('target').value+'|')).map(k=>k.split('|')[3]);const old=$('phase').value;$('phase').innerHTML=keys.map(k=>`<option value="${safe(k)}">${safe(phases[k]||k)}</option>`).join('');$('phase').value=keys.includes(old)?old:(keys.includes('blackout')?'blackout':'all');render();}
function render(){const scenario=$('scenario').value,target=$('target').value,phase=$('phase').value,ref=$('reference').value,absolute=$('metric').value==='absolute';
let out='<thead><tr><th>候補 / 運用</th>'+data.unitLabels.map(s=>'<th>'+safe(s)+'</th>').join('')+'</tr></thead><tbody>';
for(const [model,label] of Object.entries(data.models)){out+='<tr><th>'+safe(label)+'</th>';for(const unit of data.units){const key=[unit,scenario,target,phase].join('|'),record=data.scopes[key];let text='',tip='';if(!record||record.status!=='EVALUATED'){text='<span class="muted">'+safe(record?.status||'NOT RUN')+'</span>';}else if(!record.metrics[model]){text='<span class="muted">NOT RUN</span>';}else if(absolute){const v=record.metrics[model];text=`<b>${(v.MSE_eV2/1000).toFixed(2)}</b><small>[${(v.MSE_ci95[0]/1000).toFixed(2)}, ${(v.MSE_ci95[1]/1000).toFixed(2)}]</small>`;tip='b133_recursive.json → results['+key+'].metrics['+model+']';}else if(model===ref){text='<span class="muted">基準</span>';}else{const pair=model+'_vs_'+ref,v=record.contrasts[pair];if(!v){text='<span class="muted">比較 NOT RUN</span>';}else{const cls=v.excludes_zero?(v.ci95[1]<0?'lower':'higher'):'uncertain';text=`<span class="estimate ${cls}">${fmt(v.MSE_change_percent)}%</span><small>[${fmt(v.ci95[0])}, ${fmt(v.ci95[1])}] · 0 ${v.excludes_zero?'제외':'포함'}</small>`;tip=({shared:'b133_shared_reference.json',reference:'b133_direct_reference.json',original:'b133_recursive.json'}[v.source])+' → results['+key+'].contrasts['+pair+']';}}out+='<td title="'+safe(tip)+'">'+text+'</td>';}out+='</tr>';}
$('resultTable').innerHTML=out+'</tbody>';$('explainer').textContent=target+' / '+$('scenario').selectedOptions[0].textContent+' / '+(phases[phase]||phase)+' — '+(absolute?'절대 MSE와 모델별 구간. 모델 차이의 구간은 상대 변화율 화면에서 확인.':'음수 = 기준보다 작은 MSE. 구간은 해당 paired contrast의 점별 95% 군집 구간.');}
for(const id of ['target','scenario'])$(id).addEventListener('change',options);for(const id of ['phase','reference','metric'])$(id).addEventListener('change',render);options();
</script></body></html>'''
    document=document.replace('<a href="#evidence">핵심 비교</a>', '<a href="#validation">V1–V4</a><a href="#gp-logic">GP·부스팅 로직</a><a href="#averages">평균 식</a><a href="#evidence">핵심 비교</a>')
    document=document.replace('</style>', '.formula{background:#f3f7f8;border:1px solid #dce4e8;border-radius:8px;padding:16px 18px;margin:14px 0;font-family:"Cambria Math","Malgun Gothic",serif;font-size:16px;line-height:1.95;overflow-x:auto;overflow-wrap:anywhere}section{scroll-margin-top:130px}</style>')
    document=document.replace('<section id="evidence">', METHOD_EXPLANATION+'<section id="evidence">')
    document=document.replace('<section id="models"><h2>무엇을 비교하는가</h2>', '<section id="models"><h2>무엇을 비교하는가</h2><div class="note good"><b>공유 기준의 수식</b>: ŷ(q) = μ_GP(q; 실제 허용 CES 최대 16개) + f_HGB(x_history, x_fast, x_anchor).<br>f_HGB는 GP의 TRAIN 잔차 y − μ_GP를 학습한 HistGradientBoostingRegressor이며, 공유 기준은 100회 boosting이다. TRAIN에서 일곱 가용 규칙에 동일 총 가중을 준다. GP를 먼저 계산하고 보정 트리를 따로 학습하는 2단계 구조이며, 공분산과 트리를 공동 최적화하는 GPBoost는 아니다. 공유 기준은 B132의 700회 비교 모델과도 다르다.</div>')
    document=document.replace('<h3>고정한 방법론 대조의 수치</h3>', '<details><summary>과거 등록 결과 원문: 당시 기준을 보존한 별도 부록</summary><p>이 부록은 새 공유 기준 비교표가 아니다. 과거 배치의 고정한 기준·용량·평균을 그대로 보존한다. 현재 모든 모델의 공유 기준 비교는 위 조건별 표에서 확인한다.</p><h3>당시 고정한 방법론 대조의 수치</h3>')
    document=document.replace('세부 설계별 수치는 원 보고서에 있다.</p></section>', '세부 설계별 수치는 원 보고서에 있다.</p></details></section>')
    finite_ti=count-round(count*missing['CES_TI']['missing_pct']/100)
    values={'STAMP':esc(stamp),'CARDS':cards,'FILES':n(grid['files']),'REMOVED':n(removed),'GRID':n(count),'DATA_ROWS':''.join(data_rows),
        'SPIKES':n(spikes),'SPIKE_GRID':pct(100*spikes/count),'SPIKE_FINITE':pct(100*spikes/finite_ti),
        'OVERVIEW':''.join(overview),'METHOD_ROWS':''.join(method_rows),'ACTIVE':esc(active),'CURRENT':esc(current),'FITS':n(fits),
        'PLANNED':n(planned.get('planned_production_fits',0)),'HISTORY_ROWS':''.join(history_rows),
        'BACKEND':esc(str(runtime.get('device',{}).get('chosen','확인 필요'))+' / TCN linear 채택 '+str(runtime.get('adopt_TCN_linear','확인 필요'))),
        'SOURCES':source_list,'PAYLOAD':json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</',r'<\/')}
    for key,value in values.items():document=document.replace('__'+key+'__',value)
    assert '__PAYLOAD__' not in document and len(overview)==len(units)
    # UI labels stay Korean; formulas/model IDs remain as registered identifiers.
    document=document.replace('候補 / 運用','후보 / 운용').replace('比較 NOT RUN','비교 NOT RUN').replace('基準</span>','기준</span>')
    OUTPUT.write_text(document,encoding='utf8')
    manifest={'generated':stamp,'scope':'Presentation only; cached audited aggregate results, no new scoring/fits/contrasts. Current job status is a time-stamped snapshot.',
        'inputs':INPUTS,'output_sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),'output_bytes':OUTPUT.stat().st_size,
        'checks':{'B133_original_audit_passed':True,'B133_reference_audit_passed':True,'B133_shared_reference_audit_passed':True,'default_reference':'shared|observed','original_published_JSON_equals_audited_readout':True,
            'all_four_designs':list(units),'existing_result_scopes':len(compact),'missing_contrasts_display':'NOT RUN; never inferred from separate model intervals',
            'original_grid_denominator':count,'no_private_raw_observations_embedded':True,'parent_active_at_build':parent_live,'child_active_at_build':child_live}}
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({'html':OUTPUT.relative_to(ROOT).as_posix(),'bytes':OUTPUT.stat().st_size,'scopes':len(compact),'completed_fits':fits,'snapshot_active':parent_live and child_live},ensure_ascii=True))
if __name__=='__main__':main()
