---
title: "테스트 및 CI 소유권"
---

# 테스트 및 CI 소유권

Truthound 오케스트레이션에서 테스트를 추가하거나 이동할 때 이 가이드를 사용하십시오.

## 대상 독자

- 어댑터 커버리지를 추가하는 공헌자
- 새로운 회귀 테스트가 어디에 위치해야 할지를 결정하는 관리자
- 워크플로우 라우팅 또는 아티팩트 경계 업데이트

## 사용 시점

이 페이지를 사용할 때마다 당신이 결정 해야:

- 시험이 `packages/<adapter>/tests` 또는 `tests/<adapter>`에 속하는지 여부
- 어떤 비품이 공유 대 어댑터 로컬 유지
- 어떤 워크플로우가 CI에서의 행동을 증명해야 하는가?

## 사전 요구 사항

- `truthound-orchestration`의 로컬 체크 아웃
- 저장소 README에서 개발 환경
- 동작이 어댑터 네이티브 또는 리포 계약 수준인지에 대한 명확한 이해

## 캐논 소유 모델

| 위치 | 소유 | 예제 |
|----------|------|----------|
| `packages/<adapter>/tests/` | 어댑터 네이티브 유닛 및 통합 테스트 | host primitives, adapter config, 결과 쉐이핑, 호스트별 유틸리티 |
| `tests/<adapter>/` | Repo-level 계약 및 하네스 테스트 | 공식 스위트 실행기, 지원 조합에 관한 계약, CI 테스트 환경의 동작, 패키지 간 연결 |
| `tests/common/` | 모노레포 와이드 CI 및 공유 런타임 계약 | support-matrix exports, 워크플로우 라우팅, 문서 계약 검사 |

기본 규칙:

- 테스트에서 어댑터 패키지 코드와 공유 픽스처만 가져오면 package-local에 속합니다.
- 테스트에서 리포 배선, CI 계약, 설치 표면 또는 다중 패키지 동작을 확인하면 리포 루트에 속합니다.

## 최소 구성으로 시작하기

새로운 어댑터 네이티브 테스트의 경우:

```bash
PYTHONPATH=.:packages/mage/src pytest --import-mode=importlib packages/mage/tests
```

리포 레벨 dbt 계약 테스트 :

```bash
PYTHONPATH=. pytest --import-mode=importlib tests/dbt/test_first_party_suite.py
```

## 운영 환경 적용 방식

모든 어댑터 제품군을 독립된 제품 표면으로 취급합니다.

1. `packages/<adapter>/tests`에서 행복 경로 및 실패 경로 테스트를 유지
2. Repo-level 계약은 의도적이고 얇게 유지
3. 어댑터 워크플로에 의한 route CI로 호스트당 실패가 표시됨
4. 여러 어댑터에 걸쳐 중복을 줄일 때만 공유 테스트 픽스처 유지

### 선택 기준

| 질문 | 예 | 그렇지 않은 경우 |
|----------|--------|-------|
| 테스트가 하나의 어댑터 패키지만 실행합니까? | `packages/<adapter>/tests` 이하로 배치 | 계속 평가 |
| 테스트에서 리포 스크립트, CI 하네스 또는 지원 매트릭스 계약이 확인됩니까? | `tests/<adapter>` 또는 `tests/common`에서 그것을 유지 | 계속 평가 |
| 테스트에 공유 런타임 테스트 픽스처가 필요하지만 repo 하네스 동작이 필요하지 않습니까? | `common.testing`에 있는 공유한 정착물을 지키고, 그러나 시험 포장 국부적으로 두십시오 | 계속 평가 |
| 테스트에서 여러 패키지가 함께 작동하는지 확인합니까? | repo 뿌리에 그것을 지키십시오 | package-local 이 보통 맞는 표현이다. |

## 테스트 픽스처 위치

다음 픽스처 정책을 적용하세요:

- 호스트에 종속되지 않는 엔진·페이로드의 테스트 픽스처는 `common.testing` 또는 최상위 `conftest.py`에서 공유합니다.
- 호스트 컨텍스트, 어댑터 구성 모양 또는 호스트 네이티브 기대치에 대한 어댑터 로컬 `conftest.py`
- 루트 계약 고정물은 계약 자체가 repo 소유일 때만

## CI 워크플로우 소유권

각 어댑터 가족은 독립적으로 건강을 보고해야 합니다.

| 워크플로우 | 소유 |
|----------|------|
| `airflow.yml` | Airflow 패키지 네이티브 스위트 |
| `dagster.yml` | Dagster 패키지 네이티브 스위트 |
| `prefect.yml` | Prefect 패키지 네이티브 스위트 |
| `dbt.yml` | dbt 패키지 네이티브 스위트와 리포 레벨 퍼스트 파티 스위트 계약 |
| `mage.yml` | Mage 패키지 네이티브 스위트 |
| `kestra.yml` | Kestra 패키지 네이티브 스위트 |
| `shared-runtime.yml` | 공유 런타임 및 교차 적응자 공통 동작 |
| `ci-foundation.yml` | lint, 빌드, 문서 계약, 지원 매트릭스 동기화 |

### 결과 형식

- 패키지 로컬 어댑터 오류가 번들된 다중 호스트 레인이 아닌 어댑터 워크플로에 표시되어야 합니다.
- 루트 계약 실패는 `dbt` 또는 `foundation`과 같은 계약 차선에서 계속 표시되어야합니다.
- 요약 작업은 어댑터 결과를 집계해야 하며 소유권 경계를 숨기지 않아야 합니다.

## 실패 모드 및 문제 해결

| 증상 | 아마도 Cause | 수정 |
|---------|--------------|-----|
| Mage 전용 변경으로 Kestra CI가 트리거됩니다. | PR 라우팅은 여전히 어댑터를 함께 그룹화합니다. | `scripts/ci/pr_change_filter.py` 및 워크 플로우 배선 업데이트 |
| dbt 유닛 테스트는 여전히 루트에 있습니다. | adapter-native test는 한번도 마이그레이션되지 않았습니다. | repo harness를 검증하지 않는 한 `packages/dbt/tests`으로 이동하십시오. |
| 패키지 로컬 테스트에서 비품을 찾을 수 없음 | 공유된 비품은 여전히 루트 전용입니다. | 일반 테스트 픽스처를 `common.testing` 또는 어댑터 로컬 `conftest.py`로 이동 |
| CI 아티팩트 여러 어댑터 함께 번들 | 워크플로우 경계는 여전히 공유됨 | 작업 흐름과 아티팩트 이름을 어댑터로 분할 |
| 워크플로우 현실에서 support-matrix docs 표류 | 매트릭스 내보내기 로직 또는 문서 동기화가 오래됨 | 실행 `python scripts/ci/export_support_matrix.py sync-docs --path docs/compatibility.md --write` |

## 새로운 어댑터 네이티브 테스트 추가

이 체크리스트를 사용하십시오 :

1. `packages/<adapter>/tests` 아래 테스트를 넣어
2. 다른 어댑터가 실제로 재사용할 경우에만 테스트 픽스처를 공유하도록 유지
3. 어댑터 워크플로가 경로 또는 디렉토리별로 새 파일을 실행하도록 보장
4. 패키지 동작만으로는 충분하지 않은 경우에만 repo-level 계약 테스트를 추가하거나 조정하십시오.
5. PR 라우팅이 올바른 워크플로우에서 여전히 변경 사항을 가리키고 있는지 확인

## 관련 페이지

- [호환성](compatibility.md)
- [운영 준비 점검](production-readiness.md)
- [문제 해결](troubleshooting.md)
- [릴리스 절차](releasing.md)
