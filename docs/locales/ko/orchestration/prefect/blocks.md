---
title: "Prefect 블록"
---

# Prefect 블록

블록은 Prefect 통합을 위한 지속된 구성 경계입니다. 구성의 이름을 지정, 저장, 로드 및 흐름 또는 배포에 걸쳐 재사용해야 할 때 사용하십시오.

## DataQualityBlock

`DataQualityBlock`은 주요 고급 블록입니다.

```python
from truthound_prefect.blocks import DataQualityBlock

block = DataQualityBlock(engine_name="truthound", auto_schema=True)
```

`check`, `profile`, `learn` 및 스트리밍 도우미를 노출 하 고 낮은 수준의 엔진 블록 세부 정보를 숨기는 동안.

## 주요 분야

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `engine_name` | str | `"truthound"` | 엔진 사용 |
| `parallel` | bool | `False` | 병렬 Truthound 실행 사용 |
| `max_workers` | int \| 아무도 | `None` | 병렬 실행을 위한 작업자 한계 |
| `auto_schema` | bool | `False` | Truthound 자동 schema 행동 |
| `fail_on_error` | bool | `True` | 어려운 실패에 대한 대처 |
| `warning_threshold` | float \| 없음 | `None` | 실패 대신 경고 임계값 아래에 있을 때 |
| `timeout_seconds` | float | `300.0` | 기본 작업 시간 제한 |

## 공통 패턴

```python
from prefect import flow
from truthound_prefect.blocks import DataQualityBlock
from truthound_prefect.tasks import data_quality_check_task

@flow
async def validate_users(data):
    block = DataQualityBlock(engine_name="truthound")
    return await data_quality_check_task(data, block=block)
```

## EngineBlock

`EngineBlock`은 엔진 래퍼입니다. 대부분의 사용자는 `DataQualityBlock`로 시작해야합니다.

## SLABlock

`SLABlock`에 SLA 설정과 평가 기준을 저장합니다.

## 흐름에서 블록 사용

블록은 다음과 같은 경우에 가장 잘 작동합니다:

- 동일한 구성이 여러 흐름에 걸쳐 재사용됩니다.
- 배포면에 명시적 저장 구성이 필요
- 일회용 흐름 코드에서 재사용 가능한 정책을 분리하려는 경우

## 블록 관리

- 일반 Prefect 블록 수명주기를 통해 업데이트 블록
- 블록을 삭제한 후에만 흐름과 배포가 더 이상 참조하지 않습니다.
- 환경 및 인텐트에 따라 이름 블록이 Prefect UI에서 쉽게 찾을 수 있도록 합니다.

## 함께 읽을 문서

- [태스크](tasks.md)
- [플로](flows.md)
- [배포 패턴](deployment-patterns.md)
