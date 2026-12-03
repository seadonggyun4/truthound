---
title: "Dagster 작업 및 일정"
---

# Dagster 작업 및 일정

Truthound은 품질 검사가 명시적 운영 또는 자원 기반 자산 단계로 모델링 될 때 Dagster 작업에 깔끔하게 통합됩니다. 목표는 공유 Truthound 런타임 계약을 유지하면서 일정 및 자동화 Dagster-native를 유지하는 것입니다.

## 대상 독자

- Dagster 사업자는 예약 된 검증 작업을 설계
- 한 그래프에서 자산의 구체화와 품질 검사를 결합한 팀
- 재사용 가능한 품질 작업을 표준화하는 플랫폼 엔지니어

## 사용 시점

다음 경우에 이 문서를 참고하세요.

- 자원이 뒷받침하는 검사는 일정에 따라 실행되어야 합니다.
- 자산 구체화와는 별개로 전용 검증 작업이 필요합니다.
- 데이터 세트에서 `data_quality_check_op`을 재사용하고 싶습니다.

## 사전 요구 사항

- `truthound-orchestration[dagster]` 설치됨
- Dagster 정의 기반 프로젝트 레이아웃
- `DataQualityResource`과 사전 구축 된 작전에 익숙 함

## 최소 구성으로 시작하기

내보낸 op 서페이스로 작은 작업을 만듭니다.

```python
from dagster import Definitions, job
from truthound_dagster import DataQualityResource, data_quality_check_op

@job(resource_defs={"data_quality": DataQualityResource()})
def users_quality_job():
    data_quality_check_op.alias("check_users")()

defs = Definitions(jobs=[users_quality_job])
```

혼합 작업의 경우, 별도의 노드로 Materialization과 Validation을 유지하십시오:

```python
from dagster import job, op
from truthound_dagster import create_check_op

@op
def load_users():
    return read_users_dataframe()

validate_users = create_check_op(
    name="validate_users",
    rules=[{"column": "id", "check": "not_null"}],
)
```

## 운영 환경 적용 방식

다음 도형 중 하나를 사용하십시오.

| 패턴 | 가장 적합 |
|--------|----------|
| 자산 전용 일정 | 품질 논리는 자연스럽게 자산에 속합니다. |
| 전용 검증 작업 | 사업자는 별도의 운영 표면을 원한다 |
| 혼합 파이프라인 작업 | 구현 및 유효성 검사는 Dagster 그래프 하나에 있어야 합니다. |

권장 일정 정책 :

- 유효성 검사 일정을 구체화 신선도 창과 정렬 유지
- 비싼 프로필에서 별도의 "빠른 게이트"수표 또는 작업 배우기
- name jobs 엔진이 아닌 데이터셋이나 도메인의 이름을 따서

## 실패 유형과 문제 해결

| 증상 | 예상 원인 | 조치 방법 |
|--------|--------------|------------|
| 예약 실행은 성공했지만 자산의 품질 검사 결과가 오래된 경우 | 유효성 검사 작업이 구현 케이던스와 일치하지 않음 | 생산 자산 후에 실행하도록 일정 변경 |
| 검증 그래프가 너무 커짐 | 너무 많은 수표가 한 직업에 살고 있습니다. | 도메인 또는 소유권 경계로 분할 |
| 작업 디버깅하기 어렵다 | Materialization과 Validation은 같은 이름의 패턴을 공유한다. | 품질 단계에 대한 명시적 별칭 사용 |

## 관련 페이지

- [Dagster 개요](index.md)
- [작전](ops.md)
- [자산과 자산 검사](assets.md)
- [Dagster 파티션 및 자동화](partitions-automation.md)
