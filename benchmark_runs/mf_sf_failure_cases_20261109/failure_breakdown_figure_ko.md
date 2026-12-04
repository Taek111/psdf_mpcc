# DoN별 네 가지 failure case의 발생 비율

![SF와 MF의 DoN별 failure breakdown](figures/failure_breakdown_by_don_20261110.png)

각 DoN에서 왼쪽 막대는 SF, 오른쪽은 MF다. 분모는 각 방법·DoN의 **전체 완료 50 trial**이며, 각 누적 segment는 해당 case 수/50×100이다. 막대 전체 높이는 전체 실패율과 일치한다. 실패 trial 안에서의 구성비를 100%로 정규화한 그림이 아니다.

범주는 **Progress stagnation, Feature-persistent failures, Feature-switching failures, Other failures**다. 전체 실패 245건을 포함하므로 접촉이 없는 33건도 포함하고 `collisions` 대신 `failures`를 사용했다. Guard 종료는 별도 case가 아니라 결과 태그로 유지했다. `Other failures`는 0건이지만 범례에서 삭제하지 않았다. x축은 실제 측정한 18개 DoN이며 임의로 Wide/Moderate 등의 구간으로 합치지 않았다.

분류 기준은 최초 0.05 mm 기하학적 안전여유 한계 도달에서 위반 대상이 직전 최근접 대상과 같은지(persistent), 다른지(switching)를 보는 것이다. 현재 자료에는 동시 위반이 없다. 대상은 실제 pose에서 복원한 장애물 polygon·지도 경계이며, 기록되지 않은 optimizer 내부 active feature ID를 의미하지 않는다.

## 영문 caption

> Failure breakdown of CC-SF and CC-MF across the degree of narrowness (DoN). At each DoN, the left and right bars represent CC-SF and CC-MF, respectively. Each stacked segment shows the number of trials in a failure category divided by all 50 completed trials; the total bar height is the observed failure rate. Persistent and switching failures are distinguished by whether the geometric hazard violating the 0.05 mm clearance threshold is the same as or different from the nearest hazard at the preceding actual pose. Positive-clearance guard terminations are included as failures and assigned by the same criterion. Geometric hazards are obstacle polygons and map boundaries reconstructed from actual poses. Other failures were not observed.

## 파일

- [PNG](figures/failure_breakdown_by_don_20261110.png), [PDF](figures/failure_breakdown_by_don_20261110.pdf), [SVG](figures/failure_breakdown_by_don_20261110.svg)
- [원자료 건수·분모·비율 CSV](failure_breakdown_by_don_20261110.csv), [1,800 trial membership](failure_breakdown_by_don_20261110_trial_membership.csv)
- [그림 재현 코드](plot_failure_breakdown.py), [입력 hash와 집계 정의](failure_breakdown_by_don_20261110_manifest.json)

원본 B sweep CSV의 36개 방법·DoN 그룹을 직접 대조했다. 모두 완료 n=50이며, 실패 245건의 seed 집합이 분류 목록과 일치한다. PNG를 시각 검사했으며 새 주행·solver를 실행하지 않았다.
