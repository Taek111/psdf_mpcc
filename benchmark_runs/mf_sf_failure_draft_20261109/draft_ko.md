# 좁은 환경에서 CC SF와 CC MF의 실패 양상 분석 초안

사용자가 제안한 **DoN별 실패 분석은 논문에 넣을 만한 방향**이다. 성공률만으로는 드러나지 않는 차이를 실제 접촉·정지·주행 패턴으로 설명할 수 있다. 다만 핵심 주장은 우선 **“높은 DoN에서 MF의 목표 도달률이 높고, 접촉·경계 위반을 동반한 실패가 적었다”**로 두는 것이 좋다. “최근접 feature를 피하려다가 다른 feature와 충돌한다”는 설명은 이 결과를 설명할 **기전 가설**로 두고, 실제 입력 전후의 거리 변화로 뒷받침한다.

여기서 다루는 것은 초기 자세 교란에 대한 **경험적 주행 안전성과 성공의 강건성**이다. Lyapunov 안정성이나 확률적 안전 보장을 검증한 결과로 표현하지 않는다.

## 1. 현재 데이터가 보여주는 차이

분석 대상은 2026-11-05 current-SF 실행본의 B sweep이다. DoN 0.70–0.87의 18개 조건에서 SF와 MF 각각 seed 0–49, 총 1,800 trial을 사용했다. 같은 DoN·seed의 초기 pose는 두 방법에서 일치한다. Rectangle, DD, maze, A*, dt=0.1 s이며 localization error는 꺼져 있다. A의 DoN 0.75 100회와 B의 재사용 50회는 합산하지 않았다.

아래에서 **접촉·경계 위반**은 실제 초기 및 적분 후 pose 중 clearance ≤0인 표본이 한 번 이상 존재한다는 뜻이다. 장애물 접촉·겹침은 0, 지도 경계 침범은 음수이다. 주행 중 표본 사이의 연속 시간 안전성까지 뜻하지 않는다.

| DoN | SF 성공 | MF 성공 | SF 접촉·경계 위반 실패 | MF 접촉·경계 위반 실패 | SF 양수 clearance guard 실패 | MF 양수 clearance guard 실패 |
|---|---:|---:|---:|---:|---:|---:|
| 0.82 | 47/50 | 42/50 | 3/50 | 8/50 | 0/50 | 0/50 |
| 0.83 | 47/50 | 46/50 | 3/50 | 4/50 | 0/50 | 0/50 |
| 0.84 | 34/50 | 49/50 | 15/50 | 0/50 | 1/50 | 1/50 |
| 0.85 | 32/50 | 45/50 | 15/50 | 4/50 | 3/50 | 1/50 |
| 0.86 | 4/50 | 20/50 | 38/50 | 26/50 | 8/50 | 4/50 |
| 0.87 | 0/50 | 0/50 | 46/50 | 42/50 | 4/50 | 8/50 |

MF의 차이는 특히 DoN 0.84–0.86에서 크다. 성공률은 SF 대비 각각 **30, 26, 32 percentage points** 높고, 접촉·경계 위반 trial 비율은 각각 **30, 22, 24 percentage points** 낮다. 그러나 0.82에서는 SF가 더 좋고 0.87에서는 둘 다 성공이 없다. 따라서 “좁아질수록 MF가 항상 우월하다”거나 “MF는 좁은 환경에서도 안전하다”는 표현은 피한다.

동일 초기 pose의 paired 결과도 차이를 뒷받침한다. DoN 0.84/0.85/0.86에서 **MF만 성공한 pair는 16/17/17개**, **SF만 성공한 pair는 1/4/1개**다. 0.84에서는 공통 실패가 0개여서, 두 방법이 실패하는 seed가 단순히 포함 관계에 있지도 않다.

전체 B에서 SF는 761/900 성공, 접촉·경계 위반 실패 123건, 양수 clearance guard 실패 16건이다. MF는 794/900 성공, 접촉·경계 위반 실패 88건, 양수 clearance guard 실패 17건, 정체 1건이다. 이 합계는 측정한 DoN 조건을 같은 비중으로 합친 기술통계이며, 논문의 주 비교는 DoN별로 유지한다. 두 방법 모두 성공 trial에서는 비양수 clearance가 관측되지 않았다.

근거: [원본 trial과 clearance를 대조한 집계](tables/outcomes_by_don.csv), [paired 집계](tables/paired_outcomes_by_don.csv), [trial별 근거](tables/trial_outcome_evidence.csv).

## 2. 종료 결과와 실패 패턴은 분리한다

### 2.1 현재 데이터로 확정할 수 있는 종료 결과

메인 figure에는 아래 상호 배타적인 결과 분류를 권한다. **분모는 실패 수가 아니라 각 DoN의 전체 완료 trial 50개**로 고정한다. 실패 중 구성비만 표시하면 SF 16회 실패와 MF 1회 실패가 같은 높이의 막대로 보이는 문제가 생긴다.

| 분류 | 판정 | 현재 B SF / MF |
|---|---|---:|
| 목표 도달, 비양수 clearance 미관측 | 성공이며 모든 저장 pose의 clearance >0 | 761 / 794 |
| 접촉·경계 위반 동반 실패 | 미성공이며 한 번 이상 clearance ≤0 | 123 / 88 |
| 접촉 없는 guard 정지 | 모든 clearance >0이며 마지막에 stage-0 guard 반복으로 실패 | 16 / 17 |
| 진행 정체 | 위 두 실패에 해당하지 않으며 이동량 기준으로 종료 | 0 / 1 |
| 기타 또는 미분류 | 접촉 없는 solver 연속 실패, timeout, exception, 정보 부족 | 0 / 0 |

새 데이터에서 “목표 도달했지만 접촉한 trial”이 나오면 별도 항목으로 추가한다. 현재 데이터에서 0이라는 이유로 이후에도 성공과 안전을 동일시하지 않는다. 접촉 flag와 종료 사유는 원자료 표에서 각각 유지한다.

**Guard stop은 위험을 만든 입력과 구분해야 한다.** SF 139건, MF 105건의 guard 실패는 실제 per-step status와 raw input을 확인하면 모두 한 번의 연속 20-step guard episode다. 최초 guard 이후 2초 동안 물리 입력과 pose 변화가 정확히 0이다. 따라서 종료 직전의 정지 20개 표본을 위험 사건 20개로 세거나, 정지 입력 때문에 충돌했다고 해석하면 안 된다. 분석 기준 시점은 종료 시각이 아니라 **최초 guard 진입 pose와 그 직전 이동 입력**이다.

양수 clearance guard 실패의 trial 최소 clearance는 SF 0.001731–0.042016 mm, MF 0.000781–0.049985 mm로, 공통 `d_col=0.05 mm` 이하의 매우 작은 양수 값이다. 이 항목은 물리 접촉의 관측 없이 안전 여유가 소진되어 멈춘 결과다. 충분히 넓은 곳에서 불필요하게 정지한 경우라고 표현하지 않는다.

접촉·경계 위반의 세부 flag도 보존한다. 예를 들어 DoN 0.85의 SF 비양수 trial 15건 중 음수 경계 침범은 8건이다. 이 15건을 모두 “장애물 feature 전환 충돌”이라고 부를 수는 없다.

근거: [1,800 trial metadata 집계](evidence_agent/trial_evidence.csv), [244 guard episode의 입력·pose 검사](evidence_agent/guard_episode_checks.csv), [DoN별 경계 침범 집계](evidence_agent/don_summary.csv).

### 2.2 기전 분석을 위한 관측 패턴 태그

사용자의 가설은 다음 태그로 분석하는 것이 좋다. 이들은 종료 결과와 다른 축이며, 서로 중복될 수 있다. 이번에는 T1과 관련된 **최초 guard 직전 한 step의 기하학적 전이**를 두 방법의 모든 guard 실패에서 검사했다(3.3절). 정상 주행까지 포함한 전체 T1/T2 발생률이나 optimizer 내부 feature 전환은 아직 계측하지 않았다.

| 태그 | 관측해야 할 내용 | 해석 범위 |
|---|---|---|
| T1 근접 대상 간 위험 전이 | A와 멀어지는 실제 한 입력 동안 B에 가까워지고, B가 새 위험 대상이 됨 | 사용자의 가설을 가장 직접적으로 검사하는 패턴 |
| T2 반복 전환·진동 | A↔B의 지배적 위험 대상 전환이 반복되고, 회전 입력 반전 또는 낮은 진행량이 동반됨 | 전환 횟수만으로 진동이나 실패 원인을 확정하지 않음 |
| T3 동일 대상 접근·회전 접촉 | 위험 전이 없이 같은 대상의 clearance가 지속 감소하거나 회전 중 모서리가 닿음 | T1로 설명되지 않는 접근·추종 문제를 보존 |
| T4 명확한 전이 없는 진행·제약 정체 | 접촉 없이 이동량 부족 또는 제어 실패가 지속됨 | 정체라는 결과와 내부 infeasibility 원인을 구분 |
| U 판정 불충분 | feature identity, 거리 또는 시점 정보가 부족함 | 억지로 T1에 포함하지 않음 |

초기 분석은 **다중 태그 표 또는 태그별 관측률**로 제시한다. 논문 지면상 기전별 누적 막대가 꼭 필요하면 반복 전환(T2) → 단발 전이(T1) → 동일 대상 접근(T3) → 나머지(T4/U)처럼 우선순위를 먼저 고정하여 한 trial에 하나의 주분류만 준다. 중복 태그 수를 그대로 합쳐 100% 누적 막대로 만들지는 않는다.

## 3. 위험 전이를 정량화하는 방법

### 3.1 전체 주행의 위험 전이를 위한 분석 정의 제안

고정된 장애물 또는 경계 ID를 j라 하고 실제 pose qₖ에서의 거리를 dⱼ(qₖ)로 둔다. 로봇 중심–장애물 거리가 아니라 **회전한 전체 footprint와의 거리**를 사용한다. 장애물 polygon은 정확한 Euclidean clearance, 지도 경계는 signed margin으로 계산한다. 벽 polygon과 동일한 지도 경계를 중복 위험으로 세지 않는다.

한 step의 시작에서 최근접 대상 A를 선택한 뒤, **다음 시각에도 같은 A/B ID를 유지**하여 다음을 검사한다.

\[
\Delta d_A=d_A(q_{k+1})-d_A(q_k)>\eta,\qquad
\Delta d_B=d_B(q_{k+1})-d_B(q_k)<-\eta,\quad B\ne A.
\]

여기에 ① B가 전이 이전에도 근접하고, ② B가 A보다 가까운 대상이 되거나 짧은 시간 안에 위험 한계에 들어가며, ③ 서로 다른 실제 위험 대상이라는 조건을 더한다. 매 시각 정렬한 `d₁`, `d₂`만 비교하면 ID가 바뀌어 “A를 피하면서 B로 접근했다”는 설명을 검증할 수 없다.

탐색적 시작값으로 **근접 거리 δ=10 mm, 거리 변화 η=0.1 mm, 전이 후 관찰창 τ=0.5 s**를 제안한다. 보조 분석은 δ=5/10/20 mm, η=0.05/0.1/0.2 mm, τ=0.2/0.5/1.0 s로 민감도를 본다. 이 값들은 확정된 물리 상수나 이미 적용한 전수 분류 기준이 아니다. SF/MF와 성공/실패에 같은 기준을 적용하고, 결과를 본 뒤 SF의 비율이 커지도록 기준을 고르지 않는다. 최근접 tie에는 허용오차·hysteresis를 적용한다.

위험 한계는 두 개를 구분한다. **기하학적 위반은 d≤0**, guard 여유 소진은 **0<d≤0.05 mm**이다. 입력 k가 qₖ에서 qₖ₊₁을 만들었는지 raw 배열 정렬을 확인하고, 최초 위반·guard 진입 이후 정지 표본은 전이 검출에서 제외한다. 연속 검출 step은 하나의 episode로 묶되, 서로 다른 episode를 나누는 해제 조건도 고정한다.

### 3.2 권장 지표

주지표는 다음 세 개면 충분하다.

1. **접촉·경계 위반 trial 비율**: 해당 관측이 한 번 이상 있는 trial / 전체 완료 trial. 현재 계산 완료된 안전 결과 지표다.
2. **위험 전이 관측 trial 비율**: T1 또는 T2가 관측된 trial / 전체 완료 trial. 성공 trial에도 같은 검출기를 적용해야 한다.
3. **위험 전이 후 단시간 내 위반·guard 진입 비율**: 전이 episode 중 τ 이내 위반·guard 진입한 episode 비율. 단순 switching과 실패에 연결된 switching을 구별한다. 시간적 연관 지표이며 인과확률은 아니다.

보조 지표로 **다중근접 구간 1초당 전이 episode 수**를 제시하면, 주행 시간이 서로 다른 SF/MF의 노출 차이를 줄일 수 있다. 다중근접 구간은 독립된 위험 대상 두 개 이상이 δ 안에 있는 구간으로 정의한다. 해당 구간이 없는 trial의 비율은 0으로 대체하지 않고 계산 불가로 둔다. 실패 trial만 골라 전이 비율을 비교하면 성공한 MF의 전이·회복 사례를 누락하므로, 검출 대상은 전체 trial이다.

각 DoN의 trial 비율에는 Wilson 95% 구간을 제시할 수 있다. Episode들은 같은 trial 안에서 종속되어 있으므로 episode를 독립 이항 표본처럼 취급하지 않는다. 불확실성 추정은 trial 단위 재표집을 사용하고, 방법 차이는 동일 seed pair를 함께 재표집한다. 여러 DoN을 합쳐 추론할 경우 동일 seed의 반복 조건 구조도 보존한다. 여러 DoN 중 0.84–0.86을 결과 확인 후 강조했다는 탐색적 성격을 남긴다.

**Mean/P05 clearance나 입력 total variation은 보조 지표에 적합하다.** 짧은 접촉은 pooled P05에서 사라질 수 있고, guard 이후 2초 정지가 clearance와 입력 요약값에 영향을 준다. 위험 전이 가설의 주근거로 쓰기에는 직접성이 떨어진다.

### 3.3 이번에 계산한 guard 직전 기하학적 전이

위의 전체 주행 검출기와 별도로, 현재 자료에서 재현 가능한 좁은 질문을 먼저 계산했다. **“최초 guard 직전 한 입력에서 최근접 위험 대상이 바뀌고, 원래 대상과의 거리는 증가하며 새 대상과의 거리는 감소하는 실패가 몇 건인가?”**이다.

실제 구현은 13개 내부 장애물 polygon과 4개 signed map boundary를 사용한다. 중복된 외벽 polygon은 같은 벽의 지도 경계 표현으로 대체했다. 최초 guard 직전 pose와 guard 진입 pose에서 최근접 ID가 A→B로 바뀌고, 고정된 A/B에 대해 각각 거리 증가·감소가 **0.1 mm를 초과**하면 표시한다. 모든 244개 guard 실패의 geometry를 다시 계산했고, 분모는 각 DoN·방법의 전체 완료 50건이다. 나머지 성공 및 정체 trial은 이 복합 결과의 분자에 해당하지 않는다.

이 검사는 별도 δ 근접 조건이나 hysteresis를 사용하지 않으며, `argmin` 동률은 고정된 hazard 배열 순서로 처리한다. 3.1절의 향후 전체 주행 검출 기준을 모두 적용한 결과가 아니다. 보조로 최초 guard 이전 1초 안에서 같은 전이가 한 번 이상 있는지도 검사했다.

| DoN | SF 전이 동반 guard 실패 / 전체 | MF 전이 동반 guard 실패 / 전체 |
|---|---:|---:|
| 0.82 | 3/50 | 7/50 |
| 0.83 | 3/50 | 0/50 |
| 0.84 | 10/50 | 0/50 |
| 0.85 | 15/50 | 2/50 |
| 0.86 | 32/50 | 22/50 |
| 0.87 | 31/50 | 40/50 |

이는 **“전이를 동반한 guard 실패율”**이며 **“전체 feature switching 빈도”**나 **“전이가 실패를 일으킬 확률”**이 아니다. 성공주행의 무해한 전이와 회복 빈도는 아직 분석하지 않았다. 전이 여부를 outcome 하위분류로 사용하는 기술통계는 가능하지만, 성공률 차이의 원인 기여도를 계산한 것으로 해석하지 않는다.

또한 임계값 민감도가 크다. 거리 변화 기준을 **0.2 mm**로 높이면 DoN 0.86의 SF/MF 건수가 **18/50 대 21/50으로 역전**된다. 0.84에서는 기준 0.05/0.1/0.2 mm에서 SF 11/10/5건, MF 모두 0건이며, 0.85에서는 SF 16/15/13건, MF 2/2/1건이다. 따라서 이 지표는 **탐색적 보조 결과**로 두고, 주장은 임계값 선택에 의존하지 않는 접촉·경계 위반 결과에 둔다. 특히 0.86에서 전이 감소가 강건하게 입증되었다고 쓰지 않는다.

근거: [전이 동반 실패 전수 집계](geometry_agent/all_terminal_transfer_summary.csv), [1,800 trial의 판정과 거리 변화](geometry_agent/all_terminal_transfer_trials.csv), [임계값 민감도](geometry_agent/direct_transfer_threshold_sensitivity.csv), [실제 계산 정의](geometry_agent/symmetric_scan_method.json).

## 4. 논문 figure 구성

### Figure A 현재 결과로 완성할 수 있는 DoN별 실패 분석

![DoN별 SF와 MF의 관측 결과 및 paired 성공 차이](figures/mf_sf_outcomes_by_don.png)

**(a) SF, (b) MF:** 동일 축의 누적 막대. 각 막대의 전체 높이는 n=50이며 목표 도달, 접촉·경계 위반 실패, 양수 clearance guard 실패, 정체로 구분한다. DoN 0.70–0.87 전 범위를 유지한다. 색 외에 hatch로 guard 실패를 구분한다.

**(c) Paired 성공 비교:** MF만 성공한 pair와 SF만 성공한 pair를 위·아래로 표시한다. 독자가 성공률 차이가 같은 초기조건에서 발생했음을 확인할 수 있다. 음수 막대는 음수 trial 수가 아니라 SF만 성공한 pair를 아래쪽에 배치한 것이다. 두 방법 모두 성공·실패한 pair 수는 보조 표에 둔다.

이 figure는 **관측 결과의 분해**다. 아직 T1/T2의 전수 분류가 없으므로 제목을 “Feature-switching-induced failure rate”로 붙이지 않는다. 기존 성공률 figure의 Wilson 구간과 함께 쓰고, 접촉률의 Wilson 구간은 [수치표](tables/outcomes_by_don.csv)에 제공한다. 이 그림의 막대는 관측 건수이며 추정 오차막대는 표시하지 않았다.

**영문 caption 초안**

> Observed outcomes of CC-SF and CC-MF across the degree of narrowness. Each bar represents 50 completed trials with matched seeds and initial poses. Failures are separated into those with at least one nonpositive geometric-clearance sample, guard termination with strictly positive sampled clearance, and stagnation. Nonpositive clearance includes obstacle contact/overlap and map-boundary violation. The bottom panel shows discordant success outcomes for paired trials. Clearance is evaluated at the initial pose and after each plant integration with a sampling interval of 0.1 s; the categories describe observed outcomes rather than identified causal mechanisms.

### Figure B 탐색적 전이 지표와 임계값 민감도

![Guard 직전 기하학적 전이를 동반한 실패율과 거리 변화 임계값 민감도](figures/terminal_transfer_sensitivity.png)

같은 DoN 축에서 거리 변화 임계값 0.05/0.1/0.2 mm를 나란히 보여준다. 가운데 panel의 음영은 Wilson 95% 구간이며, 세 panel의 차이는 정의 민감도이지 신뢰구간이 아니다. 0.86에서 방법 간 순서가 바뀌고 0.87에서 MF의 해당 패턴이 더 많다는 점을 그대로 보여준다. 본문 지면이 부족하면 Figure B는 supplement로 보내고, Figure A와 아래 대표 사례를 본문에 둔다.

### Figure C 위험 전이 가설을 설명하는 대표 사례

![DoN 0.84 seed 22의 고정 위험 대상별 거리 변화와 paired MF 주행](geometry_agent/case_don84_seed22.png)

**DoN 0.84, seed 22**에서 SF의 t=5.4→5.5 s 입력은 `v=−0.030364 m/s`, `ω=0.009235 rad/s`였다. 이 한 입력으로 장애물 0과의 거리는 **0.379→2.871 mm** 증가했지만, 왼쪽 경계 여유는 **0.874→−0.873 mm**로 감소했다. 이후 guard가 진입해 정지했고, 같은 초기조건의 MF는 목표에 도달했다. MF의 전체 주행 최소 clearance는 0.118592 mm다.

두 보조 사례는 서로 다른 종료 결과를 구별한다.

| DoN / seed | 한 입력의 시간 구간 | 멀어진 대상과 거리 | 가까워진 대상과 거리 | SF 결과 | Paired MF |
|---|---|---|---|---|---|
| 0.84 / 0 | 4.9→5.0 s | 왼쪽 경계 0.676→0.813 mm | 장애물 0 1.434→0 mm | 접촉 후 guard | 성공, 최소 0.286589 mm |
| 0.84 / 42 | 3.5→3.6 s | 왼쪽 경계 1.852→2.733 mm | 장애물 0 2.009→0.017858 mm | 양수 clearance guard | 성공, 최소 0.215568 mm |

이들은 **기하학적 회피·접근의 동시 발생**을 직접 보여준다. 당시 optimizer가 실제로 어느 feature를 선택했는지, 어떤 의도로 입력을 냈는지를 복원한 것은 아니다. 대표쌍은 DoN 0.84–0.86 SF 실패 중 MF가 성공한 후보에서 종료 결과별로 직접 전이, 최근 1초 전이, 작은 DoN, 작은 seed 순으로 선택했다. 결과를 기준으로 고른 설명용 사례이므로 전형성·빈도는 별도의 전수 표로 판단한다.

완성한 그림은 실제 지도·footprint, SF의 고정된 두 대상 거리, SF/MF local clearance 비교로 구성했다. 오른쪽 panel의 MF 시간은 SF 정지 위치에 가장 가까운 MF 위치에 맞춰 이동했으며 동일 elapsed-time 비교가 아니다. 이 정렬은 공간적으로 유사한 구간을 보여주는 용도이고, 두 controller가 동일 pre-event state에 있었다는 뜻은 아니다. 보조 사례: [seed 0](geometry_agent/case_don84_seed0.png), [seed 42](geometry_agent/case_don84_seed42.png), [선택 사례 수치](geometry_agent/selected_cases.csv).

논문 최종 배치는 필요하면 **지도 확대 2개 + 고정 ID 거리 곡선 + 실제 입력 곡선**으로 확장한다. 같은 DoN·seed의 SF 실패/MF 성공을 비교하고, A/B 위험 대상, 시간 순 footprint, 최초 guard pose를 표시한다. 지도는 같은 공간 범위와 축척을 사용한다.

거리 plot은 `d_A`, `d_B`, 전체 최소 clearance를 고정 ID로 그린다. 위험을 만든 직전 실제 입력과 guard 진입 시점을 분리하고, input plot의 step 구간과 pose 시각을 정렬한다. MF는 SF와 속도가 달라 같은 절대시간의 pose 비교가 불공정할 수 있으므로, 같은 공간 구간을 통과하는 부분을 비교한다. SF의 정지 위치에 대응하는 공간 anchor와 각 방법의 시간축을 명시한다.

대표 사례는 **현상을 설명하는 증거**이며 그 빈도를 증명하지 않는다. 반대 결과가 나온 DoN 0.82도 Figure A에서 유지한다. 전체 주행 T1/T2 분석이 끝나면 그때 DoN별 전체 위험 전이 trial 비율과 CI를 추가할 수 있다.

## 5. Feature 가설의 해석에 필요한 구현 차이

현재 실행본의 feature는 장애물 ID 자체가 아니다. Rectangle에서는 장애물 cluster마다 **로봇 꼭짓점→장애물 edge 후보 4개와 장애물 endpoint→로봇 edge 후보 4개**, 최대 8개를 구성한다. SF는 scalar PSDF의 active separation feature에서 얻은 gradient로 projected variance를 구성하고, MF는 여러 후보의 거리·gradient를 위험 평가에 사용한다.

따라서 실제 pose에서 장애물별 top-2 거리로 재구성한 전이는 **서로 다른 기하학적 위험 대상의 전이 proxy**이다. 같은 장애물 내부의 edge/vertex 전환을 놓칠 수 있고, 반대로 후보 top-2가 같은 물리 접촉을 두 방식으로 표현할 수도 있다. 독립적인 다중 위험과 후보 중복을 구분해야 한다.

더 중요한 차이는 **SF의 chance row는 hard인 반면 MF의 risk row는 soft**라는 점이다. MF는 hard PSDF guard를 유지하지만 risk row에는 linear 100, quadratic 1의 slack penalty가 있다. 두 방법의 `d_min=0.1 mm`, `d_col=0.05 mm`, `chance_epsilon=0.1`, backup 비활성화는 같아도, 현재 비교는 feature 개수만 바꾼 ablation이 아니다.

Raw trace에는 실제 pose·입력·solver status는 있지만, 당시 warm-start horizon별 feature ID, covariance, chance margin, slack, predicted constraint residual은 없다. 실제 pose에서 feature를 다시 계산한 결과를 당시 optimizer가 사용한 feature라고 부르지 않는다. 그러므로 **“MF의 결과가 다중 feature 고려의 이점과 부합한다”**는 해석은 가능하지만 **“feature 전환을 제거했기 때문에 개선되었다”**는 단일 인과 주장은 아직 어렵다.

실행 소스 근거: [feature 구성](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/models/augmented_psdf.py), [SF 제약](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/control/cc_sf_optimizer.py), [MF 제약](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/control/cc_mf_optimizer.py), [resolved 파라미터](../rectangle_don_sweep_50_20261105_current_sf/optimizer_parameters.json).

## 6. 논문 본문에 사용할 문장 초안

> 좁은 통로에서의 주행 성능 차이를 분석하기 위해 목표 도달 여부와 접촉·경계 위반 관측을 분리하였다. DoN 0.84, 0.85, 0.86에서 CC-SF의 성공률은 각각 68%, 64%, 8%였으며 CC-MF는 98%, 90%, 40%였다. 동일 조건에서 접촉·경계 위반이 관측된 trial 비율은 CC-SF의 30%, 30%, 76%에서 CC-MF의 0%, 8%, 52%로 감소하였다. 동일 초기 pose를 사용하는 paired 비교에서도 CC-MF만 성공한 경우가 각각 16, 17, 17건으로 CC-SF만 성공한 1, 4, 1건보다 많았다. 이는 측정한 높은 DoN 구간에서 CC-MF가 더 높은 목표 도달률과 더 낮은 관측 위반율을 보였음을 나타낸다. 다만 DoN 0.82에서는 CC-SF의 성공률이 높았고, 0.87에서는 두 방법 모두 성공하지 못하였다.

> 실패 직전의 실제 궤적에서는 한 위험 대상으로부터의 clearance가 증가하는 동안 다른 대상의 clearance가 감소하는 양상이 확인되었다. 최초 guard 직전 한 step에서 최근접 위험 대상이 바뀌고 두 거리 변화가 각각 0.1 mm를 초과하는 경우를 탐색적으로 집계하면, DoN 0.84와 0.85에서 해당 실패는 CC-SF의 10/50, 15/50에서 CC-MF의 0/50, 2/50으로 감소하였다. 이러한 관측은 다중근접 상황의 위험 전이 가설과 일치한다. 다만 이 검사는 optimizer 내부 feature가 아닌 실제 기하학적 위험 대상의 전이를 측정하며, DoN 0.86에서는 거리 변화 임계값에 따라 방법 간 순서가 바뀌었다. 현재 비교에는 chance 제약의 hard/soft 처리 차이도 포함되므로, 관측된 개선을 feature 수만의 인과효과로 해석하지 않는다.

두 번째 문단은 **탐색적 기하 패턴을 이용한 가설 해석**이다. “SF의 실패 대부분이 feature switching에서 비롯되었다” 또는 “MF가 그 failure mode를 제거하였다”는 인과 문장으로 바꾸지 않는다.

## 7. 후속 작업의 우선순위

1. **현재 결과로 논문 초안 구성:** Figure A의 접촉·guard 분류와 Figure C 대표 사례를 본문에 사용하고, 탐색적 전이 지표·민감도인 Figure B를 보조자료에 둔다. 세 그림과 근거 수치는 이 초안에서 작성했다.
2. **기전의 빈도 정량화:** 검출 기준을 고정하고 1,800 trial 전체에 동일하게 T1/T2를 적용한다. 성공 trial의 정상 전환·회복도 포함하고, 임계값 민감도 및 U 비율을 보고한다. 이것은 저장 자료의 offline 분석으로 가능하다.
3. **feature 자체의 주장 강화:** 동일 초기조건의 별도 진단 실행에서 horizon별 active feature ID, 후보 거리·gradient, chance margin, slack, solve status, 실제 입력을 저장한다. 같은 물리 접촉을 나타내는 중복 후보를 묶는다. 현재 timing cohort와 합치지 않는다.
4. **인과적 분리:** SF/MF의 hard/soft 처리, slack penalty, noise·risk budget, horizon, warm-start 등 나머지 조건을 맞춘 ablation을 별도로 설계한다. 동일 pre-event state에서 입력과 다음 상태의 모든 위험 대상 거리를 비교하면 “현재 A의 회피가 B를 위험하게 만든다”는 설명을 더 직접적으로 검증할 수 있다.

이번 초안 작성에서는 새 주행, benchmark, solver 실행을 하지 않았다. 원본 report·CSV·trace는 보존하고, 새 집계 코드·figure·근거는 이 디렉토리에만 저장했다. 통계의 기준은 [기존 보고서](../rectangle_analysis_20261105_current_sf/report_ko.md)와 [실험 분석 규칙](../../docs/rectangle_benchmark_analysis_context.md)이며, 단계별 guard 판별은 실제 저장된 status sequence로 보완했다.
