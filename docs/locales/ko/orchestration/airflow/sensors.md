---
title: "Airflow 센서 및 트리거"
---

# Airflow 센서 및 트리거

다운스트림 작업이 계속되기 전에 센서는 품질 조건에서 대기합니다. 이 통합에서는 유효성 검사 시맨틱을 위해 공유 런타임에 기대면서 Airflow 네이티브를 유지합니다.

## DataQualitySensor

`DataQualitySensor` 품질 임계값이 충족되거나 시간 초과가 만료될 때까지 소스를 다시 확인합니다.

```python
from truthound_airflow import DataQualitySensor

sensor = DataQualitySensor(
    task_id="wait_for_quality",
    data_path="/opt/airflow/data/upstream_users.parquet",
    quality_threshold=0.95,
    poke_interval=60,
    timeout=3600,
    mode="poke",
)
```

## 일반적인 매개 변수

| 매개변수 | 유형 | 기본값 | 설명 |
|-----------|------|---------|-------------|
| `task_id` | str | - | 작업 ID |
| `data_path` / 소스 입력 | str | - | 경로, URI 또는 기타 지원되는 소스 |
| `quality_threshold` | float | 0.95 | 품질 관리 |
| `poke_interval` | int | 60 | 폴링 간격 |
| `timeout` | int | 3600 | 전체 대기 시간 |
| `mode` | str | `"poke"` | `poke` 또는 `reschedule` |
| `engine_name` | str | `"truthound"` | 명시적 엔진 재정의 |

## DeferrableDataQualitySensor

대기 시간이 길어 작업자 슬롯이 낭비될 때는 `DeferrableDataQualitySensor`를 사용합니다.

## TruthoundSensor

Truthound-first 엔진 선택을 명시적으로 원할 때 `TruthoundSensor`을 사용하십시오.

## 트리거

Airflow 패키지에는 트리거 지원도 포함되어 있으므로 지연 가능한 센서 동작이 동일한 자사 품질 의미 체계와 일치할 수 있습니다. 트리거를 지연 가능한 실행 메커니즘으로 취급하고 DAG 작성 표면과 같은 센서로 취급합니다.

## 사용 예

```python
from airflow import DAG
from truthound_airflow import DataQualitySensor, DataQualityCheckOperator
from datetime import datetime

with DAG(
    dag_id="quality_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
) as dag:
    wait_for_quality = DataQualitySensor(
        task_id="wait_for_quality",
        data_path="/opt/airflow/data/upstream_users.parquet",
        quality_threshold=0.99,
        poke_interval=300,
        timeout=7200,
    )

    process_data = DataQualityCheckOperator(
        task_id="process_data",
        data_path="/opt/airflow/data/upstream_users.parquet",
        rules=[{"column": "user_id", "type": "not_null"}],
    )

    wait_for_quality >> process_data
```

## SensorConfig

여러 DAG 또는 센서에서 재사용 가능한 기본값을 원할 때 `SensorConfig`을 사용합니다.

## 센서 동작

1. Airflow은 센서를 구성된 일정에 따라 호출합니다.
2. 소스는 공유 런타임을 통해 정규화됩니다.
3. 구성된 임계값에 대해 검사가 실행됩니다.
4. 센서는 임계값이 충족될 때만 성공을 반환합니다.
5. 타임아웃 또는 반복된 실패는 다른 Airflow 센서 오류와 마찬가지로 DAG에 계속 표시됩니다.

## 모드

대기 시간이 길거나 작업자 효율이 중요할 때는 `reschedule` 모드를 권장합니다.

## 함께 읽을 문서

- [오퍼레이터](operators.md)
- [SLA와 콜백](sla.md)
- [활용 예제](recipes.md)
