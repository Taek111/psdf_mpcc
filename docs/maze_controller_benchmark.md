# Maze 주행 실험 · OBCA, DCBF, PSDF-MPC, GJK-EPA-MPC

2026-12-06 기준 실험 조건과 계측 범위를 정리했다. Python runner 작성과 500회 주행은 WSL의 Codex에서 이어서 진행한다.

## 실험 조건

| 항목 | 설정 |
| --- | --- |
| 환경 및 동역학 | 기존 `maze`, differential drive, plant timestep 0.1 s |
| Rectangle footprint | 길이 0.150 m, **폭 0.075 m**. 통로 폭 0.150 m 기준 DoN 0.50. `rectangle_geometry`에 길이와 폭을 명시한다. |
| 비교 방법 | OBCA, DCBF, PSDF-MPC GPU, PSDF-MPC CPU, GJK-EPA-MPC |
| 반복 수 | 방법별 100회, 총 500회. Seed 0–99를 다섯 방법에 공통 적용한다. |
| 초기 perturbation | World-frame `x`, `y`, `theta`에 독립 Gaussian perturbation. σx = σy = 0.05 m, σθ = 0.10 rad. 기존 sampler의 성분별 ±3σ 범위를 적용한다. |
| 시작 pose 수락 | Rectangle footprint의 초기 clearance가 **0.010 m 이상**인 첫 표본을 해당 seed의 시작 pose로 사용한다. 기각하면 같은 seed의 RNG에서 같은 σ로 다시 추출한다. |
| Reference path | Maze의 nominal start와 goal로 기존 A* + Line of Sight를 한 번 실행한다. 동일한 XY polyline을 500회 모두의 global reference와 RMSE 평가에 사용한다. Local reference는 기존 generator가 각 주행의 현재 상태에서 계산한다. |
| 종료 조건 | 최대 simulation time 60 s. 기존 목표 도달 판정과 실패 기준을 사용한다. 4 s 구간 양 끝의 위치 차이가 0.03 m 이하이거나 solver가 20회 연속 실패하면 종료한다. |
| 실행 환경 | 동일 WSL 환경에서 순차 실행. Localization error, animation, plot, debug diagnostics는 끈다. |

`sim/start_perturbation.py`의 `sample_start_pose()`로 시작 pose 100개를 먼저 생성한다. Seed, nominal pose, 실제 pose, perturbation, 초기 clearance, 수락까지의 추출 횟수를 `start_poses.csv`에 저장한다. 시작 pose와 reference path를 고정한 후에는 주행 outcome과 관계없이 해당 seed의 pose를 그대로 유지한다.

## Controller 설정

| 비교 방법 | 현재 checkout의 실행 경로 |
| --- | --- |
| OBCA | `obca` · CasADi/IPOPT |
| DCBF | `dcbf` · CasADi/IPOPT |
| PSDF-MPC GPU | `psdf` · `device: cuda`, `use_cuda_graph: true` |
| PSDF-MPC CPU | `psdf` · `device: cpu`, `use_cuda_graph: false` |
| GJK-EPA-MPC | `gjk` · CPU GJK/EPA distance와 pose gradient, PSDF-MPC와 동일한 acados SQP-RTI OCP 구조 |

두 PSDF 실행의 OCP 파라미터는 동일하게 유지한다. GJK-EPA-MPC에도 동일한 OCP 파라미터를 적용하고, OBCA와 DCBF는 현재 구현의 기본 튜닝을 유지한다. GPU 모드의 `device`는 PSDF query backend를 뜻한다. Acados solver는 두 PSDF 모드 모두 CPU에서 실행한다. GPU 실행에서는 실제 CUDA device와 graph capture를 확인하고 manifest에 남긴다.

## 계측 및 집계

| 지표 | Trial별 계산 | Controller별 집계 |
| --- | --- | --- |
| Tracking RMSE (m) | 실제 초기 및 적분 후 XY 위치에서 공통 reference polyline의 최근접 **선분**까지의 Euclidean 거리를 구해 RMS를 계산한다. | 유효한 trial별 RMSE의 평균과 표본 수 |
| Mean/P95 computation time (ms) | `time.perf_counter()`로 controller 진입부터 첫 control input 반환까지 측정한다. 장애물 갱신, optimizer setup의 파라미터 갱신, solve, 첫 입력 추출을 포함한다. 첫 호출 시간은 solver 초기화·code generation·CUDA Graph capture와 함께 별도 저장한다. Mean/P95는 이후 성공 solver step을 대상으로 계산한다. | 모든 trial의 유효 step을 합친 mean/P95와 표본 수 |
| Minimum clearance (m) | 실제 초기 및 적분 후 pose에서 rectangle과 장애물 사이 Euclidean polygon 거리 및 지도 경계 margin 중 최솟값을 구한다. 접촉·장애물 겹침은 0, 지도 경계 침범은 음수로 기록한다. | 유효한 trial별 최솟값 중 최솟값과 표본 수 |

Computation time의 측정 구간 밖에서 global/local planning, diagnostic logging, plant 적분, 파일 저장을 수행한다. 기존 `solver_times`는 legacy controller에서 내부 solver 호출만 포함할 수 있다. 다섯 방법에 동일한 control-input 진입점을 계측하고 raw step별 시간과 solver status를 함께 저장한다.

RMSE와 clearance는 trial 종료 후 실제 pose에서 계산한다. `success`, `failure`, `timeout`, `error` trial의 가용한 관측을 포함하며, 주행 표본이 없는 trial의 해당 값은 빈 칸으로 둔다. `interrupted`는 완료 수와 요약 통계에서 제외한다. 조기 종료한 trial의 RMSE는 종료 시점까지의 추종 오차다. Clearance는 0.1 s 간격의 관측값이다.

## WSL 구현 및 실행

1. `test_nmpc.py`와 `sim/simulation_mpc.py`의 기존 주행 경로를 재사용하는 Python runner를 작성한다. 현재 주행 경로는 perturbation 적용 후 global path를 생성하므로, 이번 runner에서는 nominal start로 생성한 공통 path를 명시적으로 전달한다. Controller의 obstacle update와 기존 성공·실패 판정은 유지한다.
2. `sim/start_perturbation.py`의 clearance 검사와 `utils/benchmark_trace.py`의 실제 pose 기록 경로를 재사용한다. 새 결과 디렉터리에 공통 pose와 `reference_path.csv`를 저장한 뒤, 다섯 방법을 seed 1개로 검증한다. 같은 pose와 path가 사용되는지, 실제 CPU·CUDA 선택과 계측 범위가 맞는지 확인한다.
3. 검증 후 새 결과 디렉터리에서 500회를 순차 실행한다. `trial_results.csv`는 trial별 seed, outcome, 실패 사유, RMSE, mean/P95 시간, minimum clearance를 저장한다. `control_steps.csv`에는 step별 입력 계산 시간과 solver status, `summary.csv`에는 방법별 완료 수와 지표를 저장한다. Manifest에는 실행 환경, 소스 버전, controller 파라미터, timing 범위를 남긴다.
4. 종료 후 각 방법에서 seed 0–99가 한 번씩 실행됐는지, 동일 seed의 시작 pose와 reference path가 일치하는지, 지표별 누락과 실패 건수가 얼마인지 확인한다.
