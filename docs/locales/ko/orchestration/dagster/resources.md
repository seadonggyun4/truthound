---
title: "Dagster 자료"
---

# Dagster 자료

`DataQualityResource`은 Truthound 오케스트레이션을 위한 표준 Dagster 경계입니다. 모든 곳에서 구성을 반복하지 않고 자산, op 및 자산 검사에서 일관된 엔진 동작을 원할 때 최상의 선택입니다.

## DataQualityResource

```python
from truthound_dagster.resources import DataQualityResource

resource = DataQualityResource(
    engine_name="truthound",
    timeout_seconds=300.0,
)
```

이 리소스는 host-native 메서드를 통해 공유 런타임을 노출합니다.

| 방법 | 목적 |
|--------|---------|
| `check(...)` | validation |
| `profile(...)` | profiling |
| `learn(...)` | 규칙 학습 |
| `stream_check(...)` | 경계 메모리 스트리밍 검증 |

## 설정

| 필드 | 유형 | 기본값 | 설명 |
|-------|------|---------|-------------|
| `engine_name` | str | `"truthound"` | 엔진 선택 |
| `timeout_seconds` | float | `300.0` | 기본 작업 시간 제한 |
| `fail_on_error` | bool | `True` | 하드 실패 체크 동작 |
| `warning_threshold` | float \| 없음 | `None` | 실패 대신 경고 임계값 |
| `parallel` | bool | `False` | 병렬 Truthound 실행 |
| `max_workers` | int \| 아무도 | `None` | 병렬 실행을 위한 작업자 한계 |
| `observability` | dict \| 아무도 | `None` | 관찰가능성 설정 공유 |

## EngineResource를 사용할 경우

상위 인터페이스인 `DataQualityResource`보다 엔진의 수명주기나 설정을 더 직접 제어할 때는 하위 인터페이스인 `EngineResource`를 사용합니다.

## 프리셋 설정

필드 값을 반복하는 대신 지정된 구성 스타일을 원할 때 사전 설정 구성 상수를 사용합니다.

## 리소스 메서드

```python
result = resource.check(data, rules=[{"column": "id", "type": "not_null"}])
profile = resource.profile(data)
learned = resource.learn(data)
```

## 수명 주기

이 리소스는 설정 중에 기본 엔진을 초기화하고 분해하는 동안 중지합니다. 이는 임의의 사용자 코드 내에 숨기는 대신 Dagster의 리소스 모델에 맞는 수명주기 동작을 유지합니다.

## 정의의 사용

```python
from dagster import Definitions
from truthound_dagster.resources import DataQualityResource

defs = Definitions(
    resources={"data_quality": DataQualityResource()},
    assets=[users_asset],
)
```

## 함께 읽을 문서

- [Dagster 개요](index.md)
- [작전](ops.md)
- [자산과 자산 검사](assets.md)
