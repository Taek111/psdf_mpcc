# 원인 후보와 종료 결과를 분리한 실패 분류

**최신 수정:** 사용자의 지시에 따라 여유 변화 방향 대신 **기존 대상만 위반 / 다른 대상만 위반 / 동시 위반**으로 [재분류했다](violation_identity_ko.md). 아래 원인 후보·거리 방향 표는 이전 분석 기록이며, 최신 위반 대상 분류와 구분한다.

사용자의 최신 지시에 따라 **비접촉 guard 종료는 원인 case로 사용하지 않는다.** 접촉·경계 침범·양수 clearance guard·이동량 종료는 결과 태그다. 회피 상충과 반복 진행 정체는 관측된 기전 패턴으로 유지하고, 나머지는 내부 원인을 아직 확정하지 않은 안전여유 소진으로 보관한다. 앞서 작성한 전진·후진·회전·복합 유형은 운동 형태의 보조 태그로 유지한다.

| 분류 | SF | MF | 합계 |
|---|---:|---:|---:|
| 회피 상충 관측 패턴 | 115 | 84 | 199 |
| 반복 진행 정체 패턴 | 0 | 1 | 1 |
| 나머지 안전여유 소진 — 내부 원인 미확정 | 24 | 21 | 45 |
| 전체 실패 | 139 | 106 | 245 |

분류 순서는 회피 상충 → 반복 진행 정체 → 나머지 원인 미확정이다. 한 trial을 중복 집계하지 않는다. 여기서 회피 상충은 최초 guard 직전 실제 한 interval에서 최근접 기하 대상 A→B가 바뀌고, 고정된 A까지 거리는 증가하면서 B까지 거리는 감소한 관측 패턴이다. 거리 변화의 부호 판정에 수치적 허용오차 0.000001 mm를 쓰며, 0.1 mm 이상의 변화나 optimizer 내부 active feature를 요구한 이전 탐색 지표와는 다르다. Controller의 회피 의도나 단일 인과 원인을 확정한 분류는 아니다.

원인 미확정 45건의 결과는 접촉·경계 침범 30건(SF 21, MF 9)과 양수 clearance guard 15건(SF 3, MF 12)이다. 예를 들어 MF DoN 0.84 seed 37은 같은 장애물에 대한 clearance가 1.696→0.0451 mm가 되고, 접촉 없이 stage-0 guard가 20 step 반복되어 실패했다. 이는 결과와 관측 패턴을 설명하지만, 그 입력이 왜 선택됐는지는 아직 밝히지 못한다.

전체 양수 clearance guard 실패는 SF 16건+MF 17건=33건이다. 그중 18건(SF 13, MF 5)은 회피 상충 패턴, 나머지 15건은 원인 미확정 그룹에 속한다. Guard는 원인 분류와 독립된 결과 태그이며, 이를 원인 범주에 다시 더하지 않는다.

## 같은 feature에 대해 안전하다고 예상한 입력이 다음 상태에서 위험해진 것인가

회피 상충을 제외한 접촉·경계 침범 30건에서 **최근접 기하 대상이 그대로인 경우는 MF 3건**이다. 나머지 **27건(SF 21, MF 6)은 최근접 대상이 바뀌면서 기존/새 대상의 여유가 모두 감소**했다. 따라서 30건 전체를 같은 feature에 대한 실패로 묶을 수 없다. 같은 polygon 안에서도 vertex/edge 후보는 바뀔 수 있으므로 최근접 polygon 동일성 역시 optimizer feature 동일성을 증명하지 않는다.

최근접 대상 유지 사례 중 MF DoN 0.86 seed 27은 장애물 9 clearance가 2.511→0 mm가 됐다. 나머지 둘은 MF DoN 0.77 seed 47의 왼쪽 경계 2.421→−0.114 mm, MF DoN 0.87 seed 28의 장애물 1 거리 1.290→0 mm다.

확인된 사실은 **안전여유가 있던 실제 pose에서 solver success로 반환된 입력을 적용했고, 다음 실제 pose에서 기하학적 여유를 잃었다**는 것이다. “예측 다음 pose의 정확한 비선형 제약이 만족되었는데 실제 pose에서 깨졌다”까지는 현재 raw로 확인되지 않는다.

실행본 SF/MF의 예측 hard guard는 nominal pose에서 얻은 `phi_bar + gradient_bar.T @ (q - q_bar) - d_col`의 affine 식이다. 다음 주기 stage-0 guard는 그때의 실제 pose에서 PSDF를 평가한다. 따라서 선형근사 제약과 실제 기하 값 사이의 차이가 가능한 설명이다. 다만 당시 predicted/nominal pose, active feature ID, affine·exact residual이 저장되지 않아 각 trial에서 근사 오차, 최적화 잔차, 예측 상태와 실제 상태 차이 중 어느 것이 작용했는지는 확정할 수 없다. `success`는 solver status 0 기록이며 정확한 제약 만족을 별도로 검증한 기록이 아니다.

근거 소스: [PSDF affine bridge](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/control/analytic_psdf_casadi.py), [SF 제약·guard](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/control/cc_sf_optimizer.py), [MF 제약·guard](../rectangle_don_sweep_50_20261105_current_sf/source_snapshot/control/cc_mf_optimizer.py).

현재 SF/MF 실패 cohort에는 별도의 timeout, exception, solver 연속 실패 종료가 없다. 실제 종료 사유는 반복 stage-0 guard 244건과 이동량 기준 정체 1건이다. 주행 중 solver 실패 step이 존재하는 것과 그것을 terminal failure category로 갖는 것은 구별한다.

최신 근거: [원인 후보와 결과를 분리한 trial 목록](cause_pattern_trials.csv), [원인 후보 × 결과 교차 집계](cause_pattern_outcome_counts.csv). `revised_case_*.csv`는 이전의 결과 혼합 분류 기록이며 최신 원인 분류로 사용하지 않는다. 기존 raw data와 분석 결과를 재사용했으며 새 주행은 실행하지 않았다.
