---
title: "Airflow 운영자"
---

# Airflow 운영자

Airflow 연산자는 DAG에서 Truthound의 주요 실행 경계입니다. Airflow 내에서 스케줄링, 재시도, 작업 ID 및 XCom 동작을 유지하면서 소스 정규화, 엔진 결정 및 결과 의미론을 공유 런타임에 위임합니다.

## DataQualityCheckOperator

작업이 데이터 집합의 유효성을 검사하고 구성된 정책에 따라 계속, 경고 또는 실패해야 하는 경우 `DataQualityCheckOperator`을 사용합니다.

```python
from truthound_airflow import DataQualityCheckOperator

check = DataQualityCheckOperator(
    task_id="quality_check",
    data_path="/opt/airflow/data/users.parquet",
    fail_on_error=True,
    rules=[
        {"column": "user_id", "type": "not_null"},
        {"column": "email", "type": "unique"},
    ],
)
```

일반적인 용도 :

- gate 다운스트림 태스크
- 구조화된 검증 결과를 XCom에 게시
- 연결 지원 소스를 일류 Airflow 작업으로 래핑
- 빠른 연기 점검을 위해 Truthound 자동 스키마 유효성 검사를 실행하십시오.

## DataQualityProfileOperator

엄격한 패스/실패 검증 대신 DAG에 설명이 필요한 경우 `DataQualityProfileOperator`을 사용합니다.

```python
from truthound_airflow import DataQualityProfileOperator

profile = DataQualityProfileOperator(
    task_id="profile_users",
    data_path="/opt/airflow/data/users.parquet",
)
```

## DataQualityLearnOperator

기준선 데이터에서 후보 규칙 세트를 추론해야 할 경우 `DataQualityLearnOperator`을 사용합니다.

```python
from truthound_airflow import DataQualityLearnOperator

learn = DataQualityLearnOperator(
    task_id="learn_users",
    data_path="/opt/airflow/data/baseline_users.parquet",
)
```

일반적인 패턴:

- baseline 학습하기
- 룰 세트 Rule Set
- 검토된 규칙을 사용하여 나중에 `DataQualityCheckOperator`

## DataQualityStreamOperator

`DataQualityStreamOperator`은 소스가 크거나 증가하여 bounded-memory 실행이 중요한 경우 사용합니다.

```python
from truthound_airflow import DataQualityStreamOperator

stream_check = DataQualityStreamOperator(
    task_id="stream_users",
    data_path="/opt/airflow/data/users.parquet",
    rules=[{"column": "user_id", "type": "not_null"}],
)
```

스트리밍 지원은 선택한 엔진 기능에 따라 다릅니다. 해당 경로를 명시적으로 검증해야 할 때 사전 점검을 사용하십시오.

## Truthound 특정 변종

`TruthoundCheckOperator`, `TruthoundProfileOperator` 및 `TruthoundLearnOperator`는 DAG 코드에서 Truthound 첫 번째 경로를 명시하려는 팀에 사용됩니다. 호스트 중립적 인 연산자 이름보다 선명도가 더 중요한 경우 사용하십시오.

## XCom 계약

운영자는 구조화된 결과를 게시하여 주변의 Airflow 메타데이터를 공유한 런타임 페이로드로 처리해야 합니다. 다운스트림 작업은 자체 파서 가정을 창안하는 대신 문서화된 결과 필드를 읽어야 합니다.

## 설정 안내

다음 경우에 행동을 명시적으로 하기:

- Airflow 연결 필요
- `warning_threshold` 실패보다는 오히려
- Truthound 실행 문제
- 장기간 실행된 유효성 검사를 위해 시간 초과 동작을 조정해야 합니다.

## 권장된 사용 패턴

1. 온보딩할 때 로컬 경로를 먼저 사용합니다.
2. DAG 경로가 입증되면 훅 또는 연결 지원 소스로 이동합니다.
3. 운영자 내부를 손으로 분석하기보다는 콜백 또는 다운스트림 작업에 경고 및 SLA 로직을 푸시합니다.

## 함께 읽을 문서

- [훅](hooks.md)
- [센서와 트리거](sensors.md)
- [SLA와 콜백](sla.md)
- [활용 예제](recipes.md)
