---
title: "Prefect 흐름"
---

# Prefect 흐름

Prefect 팀이 실제 사용자 경험을 조립하는 곳입니다. 로드, 검증, 프로파일링, 학습, 통지 및 게시. Truthound 패키지는 데코레이터, 팩토리 및 작업 도우미를 제공하여 해당 흐름을 읽을 수 있도록 합니다.

## 흐름 설정

이 패키지는 다음과 같은 흐름 지향 설정 유형을 노출합니다.

- `FlowConfig`
- `QualityFlowConfig`
- `PipelineFlowConfig`

## 기본 품질 검증 흐름

```python
from prefect import flow, task
from truthound_prefect.tasks import data_quality_check_task

@task
def load_data():
    return ...

@flow(name="basic_quality_flow")
async def basic_quality_flow():
    data = load_data()
    result = await data_quality_check_task(
        data,
        rules=[{"column": "id", "type": "not_null"}],
    )
    return result
```

## 프로파일링을 통한 흐름

```python
from prefect import flow
from truthound_prefect.tasks import data_quality_check_task, data_quality_profile_task

@flow(name="full_quality_flow")
async def full_quality_flow():
    data = ...
    check_future = data_quality_check_task.submit(data, rules=[{"column": "id", "type": "not_null"}])
    profile_future = data_quality_profile_task.submit(data)
    return {"check": check_future.result(), "profile": profile_future.result()}
```

## 흐름 장식자 및 팩토리

같은 오케스트레이션 모양을 반복적으로 다시 만드는 대신 재사용 가능한 패턴을 원할 때 다음을 사용하십시오.

- `quality_checked_flow`
- `profiled_flow`
- `validated_flow`
- `create_quality_flow`
- `create_validation_flow`
- `create_pipeline_flow`

## 권장된 사용 패턴

- 명시적 작업 호출로 시작
- 설정을 공유할 때 저장된 블록으로 이동
- 팀이나 데이터 세트에서 동일한 오케스트레이션 패턴이 반복될 때 흐름 장식자 또는 팩토리 채택

## 배포 지침

배포 문제를 검증 의미론과 분리하십시오:

- 흐름은 오케스트레이션을 정의합니다.
- 블록은 재사용 가능한 설정을 정의합니다.
- Prefect 배포는 일정, 작업 풀 및 환경 바인딩을 정의합니다.

자세한 내용은 [배포 패턴](deployment-patterns.md)을 참조하십시오.

## 함께 읽을 문서

- [태스크](tasks.md)
- [SLA와 훅](sla.md)
- [배포 패턴](deployment-patterns.md)
