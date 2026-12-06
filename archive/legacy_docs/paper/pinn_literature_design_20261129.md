# 핵융합 PINN 문헌과 인과 신경망 후속 설계

2026년 11월 29일. B122 완료 후 저자가 요청한 문헌 기반 재설계다. Astra가 코드와 원문을 독립 검토했으며, 다음 실험의 GPU 실행을 저자가 명시적으로 지시했다. 이번 검토에서 Claude API는 호출하지 않았다. 앞선 인증 실패 기록을 재시도하거나 성공한 검토로 바꾸지 않는다.

## 기존 결과에서 확인된 것

B122는 autograd 방정식 잔차를 실제 학습한 신경망 실험이다. 그러나 핵융합 수송 PINN의 관측연산자와 물리장 구성을 재현한 실험은 아니다. 기존 물리 검토와 Mathews의 부분 관측 연구를 참고했지만, 해당 실험의 관측량·좌표·방정식을 우리 측정자료에 연결하는 검토가 충분하지 않았다. 이 결과를 PINN 일반의 한계로 설명하지 않는다. 수치는 [감사 완료 결과](b122_pinn.md)에서 읽는다.

코드와 기존 감사 산출물로 다음 사항을 확인했다.

- 조건부 곡선의 좌표 미분은 정확하게 구현됐다. 다만 결정시각마다 current/mid/anchor 입력과 age를 포함한 서로 다른 context를 만들므로, 그 미분은 배포 예측열의 시간미분과 같지 않다. 겹치는 창의 궤적 일치도 강제되지 않는다. 이는 현재 목표값 누출이라는 뜻은 아니다.
- 과거 CES 보고값을 순간 참 온도의 정확한 경계로 취급했다. 실제 보고값에는 유한 노출과 분광 적합·잡음이 포함된다. CES Gaussian-fit 온도가 순간 주이온 온도 또는 단순 균등 노출평균이라는 등식은 검증되지 않았다.
- 표준화된 BES/ECEI 전압을 선형 열원항에 넣는 것은 경험적 closure다. 보정된 밀도·전자온도를 에너지 방정식에 넣은 것과 다르다. 주입 NBI 전력도 해당 chord의 순간 흡수열이 아니다.
- 데이터항과 시간미분 잔차항에 고정 가중치를 주어 시간척도에 따른 상대 강도가 달라진다. 차원 없는 잔차와 gradient 진단 없이 효과적인 제약 강도를 확정할 수 없다.
- 기존 감사에서 rate arm과 control의 선택된 VAL 예측에서 rate penalty 활성률은 모든 설계에서 0이었다. 저장된 TRAIN history의 활성 벌점도 따로 점검해야 하며, 이것을 물리 상한의 검증으로 해석하지 않는다.

이 구조적 한계 각각이 MSE 악화에 얼마나 기여했는지는 아직 인과적으로 분리되지 않았다. 더 오래 학습하면 해결된다고도, 물리가 틀렸다고도 결론내릴 수 없다.

## 실제 문헌과 적용 차이

| 문헌 | 실제 적용 | 확보·검토 범위 | 이번 설계에 반영 |
|---|---|---|---|
| Joung et al. 2023, GS-DeepNet, Scientific Reports 13 15799, [원문](https://www.nature.com/articles/s41598-023-42991-5) | KSTAR 자기진단과 알려진 센서·코일 기하, Maxwell/Grad–Shafranov 식과 측정 제약으로 평형을 재구성 | 기존 로컬 PDF 전문, 특히 pp.2–6; Astra 독립 확인 | 물리식과 실제 관측연산자를 함께 제한해야 한다. 자기 평형의 성공을 CES 단일 chord의 수송계수 식별로 전용하지 않는다. context 고정 미분 자체가 오류인 것은 아니다. |
| Mathews et al. 2021, Uncovering turbulent plasma dynamics via deep learning from partial observations, [저자 원문](https://arxiv.org/abs/2009.05005) | GDB 합성 플라스마의 전자밀도·전자온도 부분장과 drift-reduced Braginskii 식 | 저자 공개 원문; 합성자료 연구라는 범위 확인 | 실제 KSTAR 실험 검증과 구분한다. 우리 실험에는 합성 관측자료를 만들지 않는다. |
| Mathews et al. 2022, PRL 129 235002, [저자 원문](https://arxiv.org/html/2204.11689v2) | Alcator C-Mod GPI에서 추정한 공간분해 ne, Te, 중성입자장과 실제 R,Z 및 충돌복사 source를 사용, 연속·전자에너지 식으로 전기장 추론 | 공개 본문 식 (1)–(7), 계측·기하 설명; Astra accepted manuscript 독립 확인 | 10 ms 단일 전압 snapshot을 보정된 미세 난류장으로 간주하지 않는다. 고해상도·관측연산자 없이 같은 PDE를 넣지 않는다. |
| Seo, Kim, Nam 2024, NET 56 5396–5404, [출판사](https://doi.org/10.1016/j.net.2024.07.048), [소속기관 기록](https://cau.scholarworks.kr/item/5acadb0c-0f53-4f14-8d73-dfdd4821c589) | transport PINN solver와 FDM의 비교 | 저자·DOI·초록 및 IAEA 저자 발표 요지 확인. 출판사 PDF 403·다른 PDF 접근 timeout. 로컬 INDEX에서 해당 전문 보유 확인 못함 | 현재는 상세 IC/BC·closure 또는 KSTAR 특정 shot 설정을 원문 확인한 사실로 쓰지 않는다. 검색 결과의 제목 오염을 피한다. |
| Lee et al. 2026, NN-CES, FED 222 115518, [보관 기록](../reference/nnces_source.md) | KSTAR 원시 CES 스펙트럼에서 온도·회전을 추정하고 스펙트럼 형상 제약 사용 | 기존 로컬 전문과 source-of-record 확인 | 같은 진단의 물리적 형상 제약은 원시 스펙트럼이 있어야 직접 적용할 수 있다. 현재 제공 파일의 보고값을 원시 스펙트럼처럼 취급하지 않는다. |
| Lee et al., KSTAR NBI surrogate, [출판사](https://www.sciencedirect.com/science/article/pii/S0920379626004515?dgcid=rss_sd_all) | kinetic profile·equilibrium을 가진 NUBEAM 합성자료와 slowing-down filtered power를 사용한 NN surrogate | 출판사 공개 초록·검색으로 확인한 §3.2. issue는 December 2026으로 표시돼 온라인 공개일과 구분 | full-PDE PINN이 아닌 물리 기반 입력 설계다. 지연된 입열 기억을 직접 전달하는 가설로 사용한다. 계수·흡수열 식별을 주장하지 않는다. |
| NubeamNet, Boyer et al. 2020, [PMLR 저자 논문](https://proceedings.mlr.press/v120/boyer20a/boyer20a.pdf), [EPS 저자 발표](https://info.fusion.ciemat.es/OCS/eps2018pap/pdf/P4.1084.pdf) | 여러 slowing-down 시간척도의 power filter bank를 NN에 제공 | 공개 저자 논문·발표의 방법 설명 확인 | 고정 20, 50, 100 ms bank를 사용한다. 이 시간들은 이 데이터에서 측정한 collision time이 아니다. |

## 현재 자료에 적용하는 실험

현재 자료에서 직접 정당화할 수 있는 물리 연결은 NBI의 유한 응답 기억이다. 한 개의 인과 순환상태가 전체 실제 prefix를 따라 진행하며, CES 보고값은 입력 관측으로 받고 정확한 잠재 상태로 고정하지 않는 모형을 기준으로 삼는다. 양수성은 모든 대조에 동일하게 적용한다.

각 실제 구간에서 세 NBI 상태는

\[
\dot P_\tau=(P_{inj}-P_\tau)/\tau,\quad
P_{\tau,j}=e^{-\Delta t_j/\tau}P_{\tau,j-1}+
(1-e^{-\Delta t_j/\tau})P_{inj,j-1}
\]

를 정확한 left hold로 따른다. 미래 전력 보간은 사용하지 않는다. 처음 상태는 첫 실제 전력의 정상상태로 초기화하는 근사이며 관측된 prehistory가 아니다. 실제 segment 경계에서 reset한다. 이 식은 NN이 임의 source로 상쇄할 수 없는 고정한 입력 동역학이다.

GRU는 기존 35개 시퀀스 특징, 현재 주입전력과 세 filtered-power로 구성한 39개 입력을 받는다. full prefix를 유지하고, 실측 CES 가용 마스크와 age는 기존 인과 규칙을 그대로 쓴다. 출력은 보고온도의 양수 조건부 예측값이다. 원시 전압을 Te/ne로 이름만 바꾸지 않는다.

네 대조는 raw power 또는 raw+filtered power, 그리고 age-gated correction 또는 제한 없는 correction을 교차한다. 같은 초기화·용량·행·학습종료 정책을 사용한다. age-gated 형태는 age가 0으로 갈 때 visible CES에 고정되지만, 실제 age에서는 보정 gradient도 작게 만든다. 따라서 이 대조는 순수한 관측잡음 제거 효과를 분리하지 않는다. 출력의 두 parameterization을 비교한다.

**이것은 물리 방정식을 정확히 만족하는 NBI 입력을 결합한 인과 신경망 실험이며, 국소 열수송 PDE PINN 실험이라고 부르지 않는다.** 새로운 에너지 잔차를 임의로 붙여 원래 요청의 물리장 PINN을 수행한 것처럼 보고하지 않는다. B123이 개선되어도 수송·collision 계수를 식별했다는 결론은 불가능하다.

## 물리장 PINN의 별도 적용 조건

per-shot equilibrium과 chord/PSF 위치, R,Z→flux 좌표·기하 metric, 보정된 ne/Te와 가능한 복수 CES chord, NBI별 energy/geometry 및 국소 deposition, CES 노출·분광 적합 불확실도를 확보해야 한다. 현재의 채널 index topology는 계측 반경을 고유하게 정하지 않는다.

이 자료가 확인되면 상태 Ti(rho,t), 알려진 density/geometry/deposition과 제한된 transport closure를 묶어 에너지 보존의 약형 또는 PDE residual을 계산하고, CES 측정연산자 출력과 보고값을 비교한다. 열원·손실·확산계수를 동시에 자유 NN으로 두지 않는다. 자기평형 GS 잔차만 추가하는 것은 이온온도 nowcasting의 에너지 보존을 강제하는 일이 아니다. 원시 CES 스펙트럼을 받으면 NN-CES 계열의 spectral forward loss가 별도 직접 적용 후보가 된다.

실행·판정의 구체 조건은 [B123 사전등록](../../ces_prediction/experiments/PREREGISTRATION_B123.md)을 따른다. 네 검증설계 TRAIN/VAL에서 동일 행의 NN 대조와 fair GP+fast를 비교하고, 고정 fit 조건부 95% 구간 및 0 제외 여부를 보고한다. TEST 또는 추가 seed를 자동 실행하지 않는다.
